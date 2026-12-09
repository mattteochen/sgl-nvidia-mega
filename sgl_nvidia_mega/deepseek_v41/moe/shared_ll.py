# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v2.py (DeepseekV2MLP.forward, its CUDA clamped path).
"""The shared expert of a MoE layer with its gate_up GEMM on the low-latency MXFP8
kernel (``sm103/mxfp8_ll``; slot ``shared_ll``), 3.5-5.7 us
faster than SGLang's dense MXFP8 GEMM at 6-48 rows. On the alternate stream, as SGLang's
shared expert: the rows' MXFP8 quant in the kernel's row-tile layout (bitwise the shared
linear's own quant, scales moved; it triggers the GEMM at once), the GEMM, then SGLang's
clamped SwiGLU and down_proj, as ``DeepseekV2MLP.forward`` runs them. The chain starts
at the layer's fork: one that waits on the routed quant launches after the routed GEMMs
hold every SM and runs in their tail (measured +84 / +242 us a step at batch 1 / 8).

With slot ``shared_fold`` the GEMM runs on an interleaved copy of gate_up whose
epilogue writes the clamped SwiGLU (``sm103/swiglu_ll``), bit for bit SGLang's kernel,
so that launch goes; with ``shared_fold_quant`` it also writes ``down_proj``'s MXFP8
input as FlashInfer's quant would, so ``down_proj`` skips its own quant."""

from __future__ import annotations

import logging

import torch

from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll
from sgl_nvidia_mega.deepseek_v41.sm103.attention.q_norm_quant import mxfp8_row_tiles

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v2.py": (
        "shared_experts",
        "num_fused_shared_experts",
        "swiglu_limit",
        "allow_fused_down",
        "use_fused_clamp_act_mul",
        "_enable_nvfp4_gemm_swiglu_fusion",
        "gate_up_proj",
        "down_proj",
    ),
    "srt/layers/quantization/fp8.py": (
        "weight_scale_inv_swizzled",
        "mxfp8_dense_backend",
    ),
    "srt/layers/quantization/fp8_utils.py": ("is_flashinfer_cutedsl",),
    "srt/layers/quantization/mxfp8_input.py": (
        "Mxfp8SwizzledInput",
        "accepts_mxfp8_swizzled_input",
    ),
}


def why_not(mlp: torch.nn.Module) -> str:
    """Why the layer's shared expert cannot take the slot ("" when it can): it must run
    SGLang's CUDA clamped-SwiGLU path with an MXFP8 gate_up."""
    shared = getattr(mlp, "shared_experts", None)
    if shared is None or mlp.num_fused_shared_experts:
        return "no separate shared expert"
    if not mxfp8_ll.supported():
        return "no low-latency MXFP8 GEMM on this GPU"
    if (
        shared.swiglu_limit is None
        or shared.use_fused_clamp_act_mul
        or getattr(shared, "_enable_nvfp4_gemm_swiglu_fusion", False)
    ):
        return "not SGLang's CUDA clamped SwiGLU"
    down = shared.down_proj
    if (
        shared.allow_fused_down
        and getattr(down, "weight", None) is not None
        and down.weight.dtype == torch.uint8
        and hasattr(down, "weight_scale_inv")
    ):
        return "DeepGEMM's fused down_proj"
    gate_up = shared.gate_up_proj
    if (
        getattr(gate_up, "weight_scale_inv_swizzled", None) is None
        or gate_up.weight.dtype != torch.float8_e4m3fn
        or not gate_up.weight.is_contiguous()
    ):
        return "gate_up has no MXFP8 view"
    n, k = gate_up.weight.shape
    # N: the TP8 shard's 576 (2 x 288) ends in half a 128-row tile, which the kernel's
    # TMA zero-fills and its predicated stores drop; its swizzled scales are padded
    if n % 64 or k % 128:
        return f"gate_up {n} x {k}: the kernel takes N % 64 == 0 and K % 128 == 0"
    return ""


def why_not_quant_fold(mlp: torch.nn.Module) -> str:
    """Why down_proj cannot take the folded MXFP8 input ("" when it can)."""
    try:
        from sglang.srt.layers.quantization.mxfp8_input import (
            accepts_mxfp8_swizzled_input,
        )
    except ImportError:
        return "SGLang has no Mxfp8SwizzledInput"
    shared = mlp.shared_experts
    down = shared.down_proj
    if not accepts_mxfp8_swizzled_input(down):
        return "down_proj does not take FlashInfer's 128x4 MXFP8 input"
    inter = shared.gate_up_proj.weight.shape[0] // 2
    if down.weight.shape[1] != inter or getattr(down, "bias", None) is not None:
        return "down_proj does not read the SwiGLU rows alone"
    return ""


# FlashInfer releases with the dense GEMM down_proj's cute-dsl MXFP8 linear launches
# for the folded quant, read for where it waits on its producer grid (0.7.4: the same
# kernel sources and cute-dsl runners as 0.7.3; mm_mxfp8 adds only the opt-in
# batch_invariant branch and a per-stream workspace; 0.7.5 and 0.7.5.post1 leave
# flashinfer/gemm and mm_mxfp8 unchanged from 0.7.4)
EARLY_RELEASE_FLASHINFER = ("0.7.2", "0.7.3", "0.7.4", "0.7.5", "0.7.5.post1")


def why_not_early_release(mlp: torch.nn.Module) -> str:
    """Why the folded GEMM may not release its dependent at its loads ("" when it
    may): the dependent must be FlashInfer's cute-dsl MXFP8 GEMM, which does nothing
    before its grid wait that reads the folded quant (it then reads only after the
    whole fold grid completed)."""
    import flashinfer

    down = mlp.shared_experts.down_proj
    backend = getattr(down.quant_method, "mxfp8_dense_backend", None)
    if backend is None or not backend.is_flashinfer_cutedsl():
        return "down_proj is not FlashInfer's cute-dsl MXFP8 GEMM"
    if flashinfer.__version__ not in EARLY_RELEASE_FLASHINFER:
        return f"FlashInfer {flashinfer.__version__}: its GEMM's wait is unchecked"
    return ""


class SharedLL:
    """One layer's shared expert at 1-``max_rows`` rows."""

    def __init__(self, mlp: torch.nn.Module, max_rows: int, widths=None):
        from sgl_nvidia_mega.deepseek_v41.runtime import SLOTS

        shared = mlp.shared_experts
        gate_up = shared.gate_up_proj
        self.weight, self.weight_scale = (
            gate_up.weight,
            gate_up.weight_scale_inv_swizzled,
        )
        self.down_proj = shared.down_proj
        self.limit = float(shared.swiglu_limit)
        self.max_rows = max_rows
        self.fold = None
        self.down_ll_weight = None
        self.down_ll_scale = None
        self._down_ll_out = None
        if "shared_fold" in SLOTS:
            quant = "shared_fold_quant" in SLOTS and not why_not_quant_fold(mlp)
            early = quant and "shared_fold_early_release" in SLOTS
            if early and (why := why_not_early_release(mlp)):
                logger.warning(
                    "NVIDIA megakernel: shared_fold_early_release off (%s); the fold "
                    "releases after its stores",
                    why,
                )
                early = False
            has_ll_width = widths is None or any(w <= mxfp8_ll.MAX_ROWS for w in widths)
            use_down_ll = (
                quant
                and has_ll_width
                and "shared_down_ll" in SLOTS
                and self.down_proj.weight.shape[0] % 128 == 0
                and getattr(self.down_proj, "weight_scale_inv_swizzled", None)
                is not None
                and getattr(self.down_proj, "bias", None) is None
                and mxfp8_ll.supported()
            )
            k_pad = -(-(self.weight.shape[0] // 2) // 128) * 128 if use_down_ll else 0
            if use_down_ll:
                self.down_ll_weight, self.down_ll_scale = mxfp8_ll.pad_weight_k_128(
                    self.down_proj.weight, self.down_proj.weight_scale_inv_swizzled
                )
                self._down_ll_out = torch.empty(
                    (min(max_rows, mxfp8_ll.MAX_ROWS), self.down_proj.weight.shape[0]),
                    dtype=torch.bfloat16,
                    device=self.weight.device,
                )
            self.fold = SwigluFold(
                self.weight,
                self.weight_scale,
                self.limit,
                max_rows,
                quant=quant,
                early_release=early,
                q_stride_ll=k_pad,
            )

    def precompile(self, widths) -> None:
        """The GEMM's and the quant's kernels for these widths (the quant's row count is
        a compile-time constant); before CUDA graph capture."""
        rows = [w for w in widths if w <= self.max_rows]
        if self.fold is not None:
            self.fold.precompile(rows)
            if self.down_ll_weight is not None:
                ll_rows = [r for r in rows if r <= mxfp8_ll.MAX_ROWS]
                if ll_rows:
                    mxfp8_ll.precompile(self.down_ll_weight, ll_rows)
        else:
            mxfp8_ll.precompile(self.weight, rows)
        x = torch.zeros(
            max(rows, default=1),
            self.weight.shape[1],
            dtype=torch.bfloat16,
            device=self.weight.device,
        )
        for r in rows:
            mxfp8_row_tiles(x[:r])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The shared expert's output for BF16 rows ``x``, on the current stream."""
        from sgl_nvidia_mega.deepseek_v41 import sglang_ops

        rows = x.shape[0]
        assert 0 < rows <= self.max_rows
        x_q, x_s = mxfp8_row_tiles(x)
        if self.fold is not None:
            if self.down_ll_weight is not None and rows <= mxfp8_ll.MAX_ROWS:
                q_pad, s_pad = self.fold.forward_ll(x_q, x_s)
                return mxfp8_ll.linear(
                    q_pad,
                    s_pad,
                    self.down_ll_weight,
                    self.down_ll_scale,
                    out=self._down_ll_out[:rows],
                )
            return self.down_proj(self.fold(x_q, x_s))[0]
        gate_up = mxfp8_ll.linear(x_q, x_s, self.weight, self.weight_scale)
        h = gate_up.new_empty((rows, gate_up.shape[1] // 2))
        sglang_ops.silu_and_mul_clamp(gate_up, h, self.limit)
        return self.down_proj(h)[0]


class SwigluFold:
    """The gate_up GEMM with the SwiGLU (and with ``quant`` the MXFP8 quant) in its
    epilogue, on an interleaved copy of the weight (the layer keeps its own)."""

    def __init__(
        self,
        weight,
        weight_scale,
        limit: float,
        max_rows: int,
        *,
        quant: bool,
        early_release: bool = False,
        q_stride_ll: int = 0,
    ):
        from sgl_nvidia_mega.deepseek_v41.sm103 import swiglu_ll

        self.weight, self.weight_scale = swiglu_ll.interleave_gate_up(
            weight, weight_scale
        )
        self.limit = swiglu_ll.limit_bits(limit)
        self.inter = weight.shape[0] // 2
        self.early_release = early_release
        self.buffers = (
            mxfp8_ll.swiglu_mxfp8_buffers(weight.device.index, self.inter, max_rows)
            if quant
            else None
        )
        self.buffers_ll = (
            mxfp8_ll.swiglu_mxfp8_buffers(
                weight.device.index,
                self.inter,
                min(max_rows, mxfp8_ll.MAX_ROWS),
                q_stride=q_stride_ll,
            )
            if quant and q_stride_ll
            else None
        )

    def precompile(self, rows) -> None:
        if self.buffers_ll is not None:
            ll_rows = [r for r in rows if r <= mxfp8_ll.MAX_ROWS]
            hi_rows = [r for r in rows if r > mxfp8_ll.MAX_ROWS]
            if ll_rows:
                mxfp8_ll.precompile_swiglu(
                    self.weight,
                    ll_rows,
                    self.limit,
                    self.inter,
                    self.buffers_ll,
                    self.early_release,
                )
            if hi_rows:
                mxfp8_ll.precompile_swiglu(
                    self.weight,
                    hi_rows,
                    self.limit,
                    self.inter,
                    self.buffers,
                    self.early_release,
                )
            return
        mxfp8_ll.precompile_swiglu(
            self.weight,
            list(rows),
            self.limit,
            self.inter,
            self.buffers,
            self.early_release,
        )

    def forward_ll(
        self, x_q: torch.Tensor, x_s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Padded MXFP8 rows [M, K_pad] and 128x4 scales for ``mxfp8_ll.linear``."""
        return mxfp8_ll.linear_swiglu(
            x_q,
            x_s,
            self.weight,
            self.weight_scale,
            self.limit,
            self.inter,
            buffers=self.buffers_ll,
            early_release=self.early_release,
        )

    def __call__(self, x_q: torch.Tensor, x_s: torch.Tensor):
        """down_proj's input for these MXFP8 rows: BF16 SwiGLU rows, or their MXFP8."""
        out = mxfp8_ll.linear_swiglu(
            x_q,
            x_s,
            self.weight,
            self.weight_scale,
            self.limit,
            self.inter,
            buffers=self.buffers,
            early_release=self.early_release,
        )
        if self.buffers is None:
            return out
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        return Mxfp8SwizzledInput(*out)
