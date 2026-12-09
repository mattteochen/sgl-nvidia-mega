# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SGLang Runtime Integration for `Nvfp4MoeSmallM_Flash` (GLM-5.3-Flash SM103 NVFP4 MoE)."""

from __future__ import annotations

import dataclasses
import logging
import types
from typing import Callable, Dict, Optional, Tuple

import torch
from sglang.srt.layers.layer_boundary.output import DeferredFinalize

from . import weights as W
from .constants import HIDDEN, MOE_FLASH_MAX_M, NUM_EXPERTS, SWIGLU_LIMIT, TOP_K

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "srt/layers/layer_boundary/output.py": ("DeferredFinalize",),
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": (
        "align_fp4_moe_weights_for_flashinfer_trtllm",
        "quantize_hidden_states_fp4",
    ),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/layers/moe/topk.py": (
        "TopKOutputFormat",
        "BYPASSED",
        "STANDARD",
        "PACKED",
        "output_format",
        "topk_config",
        "num_expert_group",
        "correction_bias",
    ),
}

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class PreparedMoeLayer:
    """Packed SM103 MoE metadata stored outside SGLang layer modules."""

    fc2_records: torch.Tensor
    w2_input_scale_quant: torch.Tensor
    inter: int
    swiglu_limit: float


_RUNTIME: Optional[MegaMoeFlashRuntime] = None
_LAYOUT_VERIFIED: set[int] = set()
_PREPARED_EXPERTS: dict[int, PreparedMoeLayer] = {}


def mega_nvfp4_moe_max_m() -> int:
    return MOE_FLASH_MAX_M


def get_prepared_moe_layer(experts: object) -> Optional[PreparedMoeLayer]:
    return _PREPARED_EXPERTS.get(id(experts))


def register_prepared_moe_layer(experts: object, prepared: PreparedMoeLayer) -> None:
    _PREPARED_EXPERTS[id(experts)] = prepared


def clear_prepared_moe_layers() -> None:
    _PREPARED_EXPERTS.clear()


class MegaFp32DeferredFinalize(DeferredFinalize, frozen=True):
    """Zero-copy FP32 atomic buffer handoff from ``Nvfp4MoeSmallM_Flash`` to ``oneshot_ar_mhc``.

    The fused AR + mHC kernel reads ``out_fp32[:m]``, zeroes it in-place (avoiding
    ``cudaMemset``), adds ``gated_shared_output``, converts to BF16 in registers, and
    issues the 1-shot sentinel / ``MCAST_1SHOT`` AllReduce + mHC boundary. Any other
    reader falls back to ``finish()``, which runs ``Fp32ZeroToBf16`` (also zeroing
    ``out_fp32[:m]`` in-place) followed by the TP reduction.
    """

    out_fp32: torch.Tensor
    gated_shared_output: Optional[torch.Tensor]
    m: int
    finish: Callable[[], torch.Tensor]

    def complete(self) -> torch.Tensor:
        return self.finish()


def _pick_q_acc(inter: int, m: int) -> int:
    # SM103 q_acc split across intermediate_size_per_partition and token count M:
    #   TP8 (inter=256):  q_acc=1 for M<=8, q_acc=2 for M>=9
    #   TP4 (inter=512):  q_acc=1 for M<=6, q_acc=2 for M>=7
    #   TP2 (inter=1024): q_acc=2 for all M<=16
    if inter == 256:
        return 1 if m <= 8 else 2
    if inter == 512:
        return 1 if m <= 6 else 2
    return 2


def _verify_trtllm_layout_once(device: torch.device, inter: int) -> None:
    if inter in _LAYOUT_VERIFIED:
        return
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        align_fp4_moe_weights_for_flashinfer_trtllm,
    )

    def _process_like_server(gate, up, gate_sf, up_sf, w2, w2_sf):
        e = gate.shape[0]
        f8 = torch.float8_e4m3fn

        def _param(t):
            return torch.nn.Parameter(t, requires_grad=False)

        dummy = torch.nn.Module()
        dummy.w13_weight = _param(torch.cat([up, gate], dim=1).contiguous())
        dummy.w2_weight = _param(w2.contiguous())
        dummy.w13_weight_scale = _param(
            torch.cat([up_sf, gate_sf], dim=1).view(f8).contiguous()
        )
        dummy.w2_weight_scale = _param(w2_sf.view(f8).contiguous())
        ones = torch.ones(e, dtype=torch.float32, device=gate.device)
        dummy.w2_input_scale_quant = _param(ones.clone())
        dummy.g1_alphas = _param(ones.clone())
        dummy.g1_alphas_up = _param(ones.clone())
        dummy.moe_runner_config = types.SimpleNamespace(
            is_gated=True, activation="silu"
        )
        align_fp4_moe_weights_for_flashinfer_trtllm(dummy)
        return (
            dummy.w13_weight.data,
            dummy.w13_weight_scale.data,
            dummy.w2_weight.data,
            dummy.w2_weight_scale.data,
        )

    nbytes = W.layout_self_test(_process_like_server, device, inter=inter, experts=3)
    _LAYOUT_VERIFIED.add(inter)
    logger.info(
        "Nvfp4MoeSmallM_Flash: layout_self_test PASS for inter=%d (%d bytes verified)",
        inter,
        nbytes,
    )


class MegaMoeFlashRuntime:
    """Singleton per-rank CuTe DSL kernel cache & static workspace for Nvfp4MoeSmallM_Flash."""

    def __init__(self, device: torch.device) -> None:
        import cutlass.utils

        self.device = device
        self.max_m = mega_nvfp4_moe_max_m()
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.nclusters = int(
            cutlass.utils.HardwareInfo(dev_idx).get_max_active_clusters(4)
        )
        # Static FP32 atomic accumulation buffer (ALWAYS zeroed in-place by consumer!)
        self.out_fp32 = torch.zeros((32, HIDDEN), dtype=torch.float32, device=device)
        self.ids_buf = torch.empty((32, TOP_K), dtype=torch.int32, device=device)
        self.wts_buf = torch.empty((32, TOP_K), dtype=torch.float32, device=device)

        self._engine_cache: Dict[Tuple, object] = {}
        self._route_cache: Dict[Tuple[bool, bool], object] = {}
        self._fin_cache: Dict[bool, object] = {}

    def _get_route(self, logits_bf16: bool, bias_bf16: bool):
        key = (bool(logits_bf16), bool(bias_bf16))
        fn = self._route_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: route kernel {key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Float32, Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .routing import MoeRouteTop8_Flash

            z = Int64(0)
            fn = cute.compile(
                MoeRouteTop8_Flash(
                    max_rows=32,
                    multi_cta=True,
                    logits_bf16=key[0],
                    bias_bf16=key[1],
                ),
                z,
                z,
                Float32(1.0),
                z,
                z,
                Int32(8),
                make_fake_stream(),
            )
            self._route_cache[key] = fn
        return fn

    def _get_fin(self, add_shared: bool):
        key = bool(add_shared)
        fn = self._fin_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: finalizer add_shared={key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .engine_flash import Fp32ZeroToBf16

            z = Int64(0)
            fn = cute.compile(
                Fp32ZeroToBf16(add_shared=key),
                z,
                z,
                z,
                Int32(8),
                make_fake_stream(),
            )
            self._fin_cache[key] = fn
        return fn

    def _get_engine(
        self,
        inter: int,
        q_acc: int,
        swiglu_limit: float,
        fused_route: bool,
        logits_bf16: bool,
        bias_bf16: bool,
    ):
        key = (
            int(inter),
            int(q_acc),
            float(swiglu_limit),
            bool(fused_route),
            bool(logits_bf16) if fused_route else False,
            bool(bias_bf16) if fused_route else False,
        )
        fn = self._engine_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"Nvfp4MoeSmallM_Flash: engine {key} not precompiled before capture"
                )
            import cutlass.cute as cute
            from cutlass import Float32, Int32, Int64
            from cutlass.cute.runtime import make_fake_stream

            from .engine_flash import Nvfp4MoeSmallM_Flash

            z = Int64(0)
            fn = cute.compile(
                Nvfp4MoeSmallM_Flash(
                    inter=key[0],
                    q_acc=key[1],
                    swiglu_limit=key[2],
                    pre=2,
                    fused_route=key[3],
                    logits_bf16=key[4],
                    bias_bf16=key[5],
                ),
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                z,
                Float32(1.0),
                Int32(8),
                z,
                z,
                z,
                Int32(self.nclusters),
                make_fake_stream(),
            )
            self._engine_cache[key] = fn
        return fn

    def precompile_for_inter(
        self,
        inter: int,
        swiglu_limit: float = SWIGLU_LIMIT,
        logits_bf16_modes: Tuple[bool, ...] = (False, True),
        bias_bf16_modes: Tuple[bool, ...] = (False, True),
    ) -> None:
        q_accs = (1, 2) if inter in (256, 512) else (2,)
        # Finalizers (with and without shared add)
        self._get_fin(False)
        self._get_fin(True)
        # Non-fused engines (for 5 <= M <= 16 and pre-routed topk)
        for qa in q_accs:
            self._get_engine(inter, qa, swiglu_limit, False, False, False)
        # Routing + fused_route=True engines (for M <= 4)
        qa_small = _pick_q_acc(inter, 4)
        for lb in logits_bf16_modes:
            for bb in bias_bf16_modes:
                self._get_route(lb, bb)
                self._get_engine(inter, qa_small, swiglu_limit, True, lb, bb)

    def launch_moe_to_fp32(
        self,
        *,
        layer,
        hidden_states: torch.Tensor,
        router_logits: Optional[torch.Tensor],
        routing_bias: Optional[torch.Tensor],
        routed_scaling_factor: float,
        topk_ids: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import cuda.bindings.driver as cuda
        from cutlass import Float32, Int32, Int64
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            quantize_hidden_states_fp4,
        )

        prepared = get_prepared_moe_layer(layer)
        if prepared is None:
            raise RuntimeError(
                "Nvfp4MoeSmallM_Flash layer is missing prepared SM103 metadata"
            )
        m = int(hidden_states.shape[0])
        inter = prepared.inter
        swiglu_limit = prepared.swiglu_limit
        qa = _pick_q_acc(inter, m)
        cstr = cuda.CUstream(
            torch.cuda.current_stream(hidden_states.device).cuda_stream
        )

        # Quantize BF16 hidden_states -> linear-layout NVFP4 (exact FlashInfer TRT-LLM match)
        x_fp4, x_sf = quantize_hidden_states_fp4(
            hidden_states, layer.w13_input_scale_quant
        )
        x_fp4_u8 = x_fp4.view(torch.uint8).contiguous()
        x_sf_u8 = x_sf.view(torch.uint8).contiguous()

        out_slice = self.out_fp32[:m]

        if topk_ids is not None and topk_weights is not None:
            ids_arg = topk_ids.to(torch.int32).contiguous()
            wts_arg = topk_weights.to(torch.float32)
            if routed_scaling_factor != 1.0:
                wts_arg = wts_arg * float(routed_scaling_factor)
            wts_arg = wts_arg.contiguous()
            eng = self._get_engine(inter, qa, swiglu_limit, False, False, False)
            id_ptr = Int64(ids_arg.data_ptr())
            wt_ptr = Int64(wts_arg.data_ptr())
        else:
            assert router_logits is not None and routing_bias is not None
            logits_c = router_logits.contiguous()
            bias_c = routing_bias.contiguous()
            lb = logits_c.dtype == torch.bfloat16
            bb = bias_c.dtype == torch.bfloat16
            if m <= 4:
                # In-SMEM fused top-8 routing (zero routing launch!)
                eng = self._get_engine(inter, qa, swiglu_limit, True, lb, bb)
                id_ptr = Int64(logits_c.data_ptr())
                wt_ptr = Int64(bias_c.data_ptr())
            else:
                # PDL-overlapped standalone MoeRouteTop8_Flash
                r_fn = self._get_route(lb, bb)
                r_fn(
                    Int64(logits_c.data_ptr()),
                    Int64(bias_c.data_ptr()),
                    Float32(routed_scaling_factor),
                    Int64(self.ids_buf.data_ptr()),
                    Int64(self.wts_buf.data_ptr()),
                    Int32(m),
                    cstr,
                )
                eng = self._get_engine(inter, qa, swiglu_limit, False, False, False)
                id_ptr = Int64(self.ids_buf.data_ptr())
                wt_ptr = Int64(self.wts_buf.data_ptr())

        eng(
            Int64(layer.w13_weight.data.data_ptr()),
            Int64(x_fp4_u8.data_ptr()),
            Int64(x_sf_u8.data_ptr()),
            id_ptr,
            wt_ptr,
            Int64(layer.g1_alphas.data.data_ptr()),
            Int64(layer.g2_alphas.data.data_ptr()),
            Int64(prepared.w2_input_scale_quant.data_ptr()),
            Float32(routed_scaling_factor),
            Int32(m),
            Int64(out_slice.data_ptr()),
            Int64(layer.w13_weight_scale.data.data_ptr()),
            Int64(prepared.fc2_records.data_ptr()),
            Int32(self.nclusters),
            cstr,
        )
        return out_slice

    def finalize_fp32_to_bf16(
        self,
        out_fp32: torch.Tensor,
        shared_output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import cuda.bindings.driver as cuda
        from cutlass import Int32, Int64

        m = int(out_fp32.shape[0])
        out_bf16 = torch.empty(
            (m, HIDDEN), dtype=torch.bfloat16, device=out_fp32.device
        )
        add_shared = shared_output is not None and shared_output.numel() > 0
        sh_ptr = (
            Int64(shared_output.contiguous().data_ptr()) if add_shared else Int64(0)
        )
        cstr = cuda.CUstream(torch.cuda.current_stream(out_fp32.device).cuda_stream)
        self._get_fin(add_shared)(
            Int64(out_fp32.data_ptr()),
            sh_ptr,
            Int64(out_bf16.data_ptr()),
            Int32(m),
            cstr,
        )
        return out_bf16


def get_mega_moe_flash_runtime(
    device: Optional[torch.device] = None,
) -> Optional[MegaMoeFlashRuntime]:
    global _RUNTIME
    if _RUNTIME is None:
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (10, 0):
            return None
        dev = device or torch.device("cuda", torch.cuda.current_device())
        _RUNTIME = MegaMoeFlashRuntime(dev)
    return _RUNTIME


def prepare_nvfp4_moe_layer(layer, quant_method) -> bool:
    """Pack FC2 records & precompile Nvfp4MoeSmallM_Flash for GLM-5.3-Flash MoE layers.

    Raises ``ValueError`` / ``RuntimeError`` on contract or preparation failures
    instead of silently falling back.
    """
    if get_prepared_moe_layer(layer) is not None:
        return True
    rc = getattr(layer, "moe_runner_config", None)
    if rc is None:
        raise ValueError("Nvfp4MoeSmallM_Flash requires layer.moe_runner_config")
    if not rc.is_gated or rc.activation != "silu":
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires gated silu, got is_gated={rc.is_gated!r} "
            f"activation={rc.activation!r}"
        )
    raw_lim = getattr(rc, "gemm1_clamp_limit", None)
    if raw_lim is None:
        raw_lim = getattr(rc, "swiglu_limit", None)
    if raw_lim is None or abs(float(raw_lim) - SWIGLU_LIMIT) > 1e-6:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires swiglu_limit == {SWIGLU_LIMIT!r}, "
            f"got {raw_lim!r}"
        )
    swiglu_limit = float(raw_lim)

    if not torch.cuda.is_available():
        raise RuntimeError("Nvfp4MoeSmallM_Flash requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (10, 0):
        raise RuntimeError(
            f"Nvfp4MoeSmallM_Flash requires SM100+, got sm_{major}{minor}"
        )
    if not getattr(quant_method, "enable_flashinfer_trtllm_moe", False):
        raise ValueError("Nvfp4MoeSmallM_Flash requires enable_flashinfer_trtllm_moe")
    if getattr(quant_method.quant_config, "use_per_token_activation", False):
        raise ValueError("Nvfp4MoeSmallM_Flash does not support per-token activation")
    if int(getattr(layer, "num_experts", 0) or 0) != NUM_EXPERTS:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires {NUM_EXPERTS} experts, "
            f"got {getattr(layer, 'num_experts', None)!r}"
        )
    if int(getattr(layer, "num_local_experts", 0) or 0) != NUM_EXPERTS:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires {NUM_EXPERTS} local experts, "
            f"got {getattr(layer, 'num_local_experts', None)!r}"
        )
    if int(getattr(layer, "moe_ep_size", 1) or 1) != 1:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires moe_ep_size == 1, "
            f"got {getattr(layer, 'moe_ep_size', None)!r}"
        )
    if int(getattr(layer, "top_k", 0) or 0) != TOP_K:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires top_k == {TOP_K}, "
            f"got {getattr(layer, 'top_k', None)!r}"
        )
    if int(getattr(layer, "hidden_size", 0) or 0) != HIDDEN:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires hidden_size == {HIDDEN}, "
            f"got {getattr(layer, 'hidden_size', None)!r}"
        )
    padded_h = getattr(layer, "trtllm_padded_hidden_size", None)
    if padded_h is not None and int(padded_h) != HIDDEN:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires trtllm_padded_hidden_size == {HIDDEN}, "
            f"got {padded_h!r}"
        )
    inter = int(getattr(layer, "intermediate_size_per_partition", 0) or 0)
    if inter not in (256, 512, 1024):
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires intermediate_size_per_partition in "
            f"(256, 512, 1024), got {inter}"
        )

    w2_in_q = getattr(layer, "w2_input_scale_quant", None)
    if w2_in_q is None:
        raise ValueError("Nvfp4MoeSmallM_Flash requires layer.w2_input_scale_quant")
    if w2_in_q.numel() == 1:
        w2_in_q_vec = (
            w2_in_q.detach().to(torch.float32).expand(NUM_EXPERTS).contiguous()
        )
    elif w2_in_q.numel() == NUM_EXPERTS:
        w2_in_q_vec = w2_in_q.detach().to(torch.float32).contiguous()
    else:
        raise ValueError(
            f"Nvfp4MoeSmallM_Flash requires w2_input_scale_quant numel in "
            f"(1, {NUM_EXPERTS}), got {w2_in_q.numel()}"
        )
    if hasattr(layer, "g1_alphas_up") and not torch.equal(
        layer.g1_alphas.data, layer.g1_alphas_up.data
    ):
        raise ValueError("Nvfp4MoeSmallM_Flash requires g1_alphas == g1_alphas_up")

    dev = layer.w2_weight.device
    _verify_trtllm_layout_once(dev, inter)
    fc2_records = W.fc2_records(
        layer.w2_weight.data, layer.w2_weight_scale.data, inter=inter
    )
    register_prepared_moe_layer(
        layer,
        PreparedMoeLayer(
            fc2_records=fc2_records,
            w2_input_scale_quant=w2_in_q_vec,
            inter=inter,
            swiglu_limit=swiglu_limit,
        ),
    )

    rt = get_mega_moe_flash_runtime(dev)
    if rt is None:
        raise RuntimeError("Nvfp4MoeSmallM_Flash failed to initialize runtime")
    first = len(rt._engine_cache) == 0
    rt.precompile_for_inter(inter=inter, swiglu_limit=swiglu_limit)
    if first:
        logger.info(
            "Nvfp4MoeSmallM_Flash: ready (inter=%d, swiglu_limit=%.2f, max_m=%d, nclusters=%d)",
            inter,
            swiglu_limit,
            rt.max_m,
            rt.nclusters,
        )
    return True


def get_routing_bias(moe_module) -> Optional[torch.Tensor]:
    gate = getattr(moe_module, "gate", None)
    if gate is not None:
        b = getattr(gate, "e_score_correction_bias", None)
        if b is not None:
            return b
    topk = getattr(moe_module, "topk", None)
    if topk is not None:
        b = getattr(topk, "e_score_correction_bias", None)
        if b is not None:
            return b
        tc = getattr(topk, "topk_config", None)
        if tc is not None:
            b = getattr(tc, "correction_bias", None)
            if b is not None:
                return b
    return None


def _topk_output_format(moe_module):
    topk = getattr(moe_module, "topk", None)
    tc = getattr(topk, "topk_config", None) if topk is not None else None
    return getattr(tc, "output_format", None)


def _topk_num_expert_group(moe_module) -> Optional[int]:
    topk = getattr(moe_module, "topk", None)
    if topk is None:
        return None
    tc = getattr(topk, "topk_config", None)
    n_grp = (
        getattr(tc, "num_expert_group", None)
        if tc is not None
        else getattr(topk, "num_expert_group", None)
    )
    return int(n_grp) if n_grp is not None else None


def moe_module_routing_handback_reason(
    moe_module, *, force_bypass: bool = False
) -> Optional[str]:
    """Static routing checks that run before ``gate`` and ``topk`` (0 syncs)."""
    from sglang.srt.layers.moe.topk import TopKOutputFormat

    fmt = _topk_output_format(moe_module)
    if fmt == TopKOutputFormat.PACKED:
        return "topk_output_format=PACKED"
    if fmt == TopKOutputFormat.BYPASSED or force_bypass:
        if get_routing_bias(moe_module) is None:
            return "missing_routing_bias"
        n_grp = _topk_num_expert_group(moe_module)
        if n_grp is not None and n_grp > 1:
            return f"num_expert_group={n_grp}"
    elif fmt is not None and fmt != TopKOutputFormat.STANDARD:
        return f"unsupported_topk_format={fmt}"
    return None


def mega_nvfp4_moe_handback_reason(
    moe_module,
    hidden_states: torch.Tensor,
    *,
    force_bypass: bool = False,
) -> Optional[str]:
    """Pre-gate eligibility check returning a hand-back reason or ``None`` if eligible.

    Every static and dynamic check runs before ``self.gate`` and ``self.topk`` so a
    hand-back to SGLang never executes gate or topk twice.
    """
    experts = getattr(moe_module, "experts", None)
    if experts is None or get_prepared_moe_layer(experts) is None:
        return "layer_not_prepared"
    rt = get_mega_moe_flash_runtime()
    if rt is None:
        return "runtime_unavailable"
    m = int(hidden_states.shape[0])
    if m <= 0 or m > rt.max_m:
        return f"m_out_of_range(m={m},max_m={rt.max_m})"
    if hidden_states.dtype != torch.bfloat16:
        return f"hidden_dtype={hidden_states.dtype}"
    if hidden_states.shape[-1] != HIDDEN:
        return f"hidden_dim={hidden_states.shape[-1]}"
    if getattr(moe_module, "num_fused_shared_experts", 0) != 0:
        return "fused_shared_experts"
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        return "batch_invariant_mode"
    return moe_module_routing_handback_reason(moe_module, force_bypass=force_bypass)


def can_precheck_mega_nvfp4_moe(
    moe_module, hidden_states: torch.Tensor, *, force_bypass: bool = False
) -> bool:
    """Fast pre-gate eligibility check (0 syncs, CUDA-graph safe)."""
    return (
        mega_nvfp4_moe_handback_reason(
            moe_module, hidden_states, force_bypass=force_bypass
        )
        is None
    )
