# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unified runtime for fused 1-shot rotating-sentinel AllReduce + single-pass mHC:
  - TP2 / TP4: Intra-tray NVLink 1-shot rotating-sentinel IPC AllReduce
  - TP8:       2-tray MNNVL NVSwitch hardware multicast 1-shot sentinel AllReduce
               (``MCAST_1SHOT``, with ``UNICAST_1SHOT`` fallback)
fused with single-pass SM103 4-stream mHC boundary and:
  - Plain BF16 partial (``run_ar_mhc``)
  - FlashInfer top_k=8 deferred MoE finalize + shared-add (``run_deferred_moe_ar_mhc``)
  - MegaMoE (``Nvfp4MoeSmallM_Flash``) FP32 atomic buffer read + in-place zero +
    shared-add (``run_deferred_fp32_ar_mhc``)

Environment flags:
  SGLANG_OPT_ONESHOT_AR_MHC=1           Enable fused 1-shot AR + mHC on TP2/TP4/TP8 for M <= 32
  SGLANG_OPT_DEFER_MOE_FINALIZE=1       Fold MoE finalize + shared add into fused AR + mHC
  SGLANG_OPT_ONESHOT_AR_MHC_PDL=1       Use SM103 PDL (default 1)
  SGLANG_OPT_ONESHOT_AR_MHC_TP8_MODE=0  0=MCAST_1SHOT (default), 1=UNICAST_1SHOT
  SGLANG_OPT_ONESHOT_AR_MHC_CACHE_DIR   Override compiled extension cache directory
"""
from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load as _load_cpp_ext

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "srt/layers/dp_attention.py": ("is_dp_attention_enabled",),
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_size"',
        '"pp_size"',
        '"attn_cp_size"',
        '"tp_group"',
    ),
}

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_EXT_IPC = None
_EXT_TP8 = None
_RUNTIME: Optional["OneshotArMhcRuntime"] = None

ONESHOT_AR_MHC_MAX_M = 32
ONESHOT_AR_MHC_HIDDEN = 4096
ONESHOT_AR_MHC_HC_MULT = 4
ONESHOT_AR_MHC_POST_MULT = 2.0
ONESHOT_AR_MHC_TP8_DEADLINE_NS = 10_000_000_000  # 10 s %globaltimer fail-stop


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def is_oneshot_ar_mhc_enabled() -> bool:
    return _env_bool("SGLANG_OPT_ONESHOT_AR_MHC", default=False)


def is_defer_moe_finalize_enabled() -> bool:
    return _env_bool("SGLANG_OPT_DEFER_MOE_FINALIZE", default=False)


def is_oneshot_ar_mhc_pdl_enabled() -> bool:
    return _env_bool("SGLANG_OPT_ONESHOT_AR_MHC_PDL", default=True)


def _resolve_arch() -> str:
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    return "sm_103a"


def _build_ext(name: str, source_file: str, arch_override: Optional[str] = None):
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"oneshot_ar_mhc: extension {name} must be loaded before CUDA-graph capture"
        )
    arch = arch_override or _resolve_arch()
    compute = arch.replace("sm_", "compute_")

    os.environ.setdefault("MAX_JOBS", "8")
    os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "8")

    build_dir = os.environ.get("SGLANG_OPT_ONESHOT_AR_MHC_CACHE_DIR")
    if build_dir:
        build_dir = str(Path(build_dir) / f"{name}_{arch}")
    else:
        base = (
            os.environ.get("TORCH_EXTENSIONS_DIR")
            or "/tmp/sgl_nvidia_mega/ext_cache"
        )
        build_dir = str(Path(base) / f"{name}_{arch}")
    Path(build_dir).mkdir(parents=True, exist_ok=True)

    lock_path = Path(build_dir) / ".build.lock"
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            ext = _load_cpp_ext(
                name=name,
                sources=[str(_THIS_DIR / source_file)],
                extra_include_paths=[str(_THIS_DIR)],
                extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++20",
                    f"-gencode=arch={compute},code={arch}",
                    "--use_fast_math",
                    "--diag-suppress=39,161,174,177,186,940",
                ],
                build_directory=build_dir,
                verbose=_env_bool("ONESHOT_AR_MHC_VERBOSE", default=False),
            )
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    return ext


def load_oneshot_ar_mhc_extension(arch_override: Optional[str] = None):
    """Compile (with flock) and load TP2/TP4 IPC extension."""
    global _EXT_IPC
    if _EXT_IPC is None:
        _EXT_IPC = _build_ext(
            "oneshot_ar_mhc_sm103_ext",
            "oneshot_ar_mhc_sm103.cu",
            arch_override=arch_override,
        )
    return _EXT_IPC


def load_oneshot_mnnvl_tp8_extension(arch_override: Optional[str] = None):
    """Compile (with flock) and load TP8 MNNVL extension."""
    global _EXT_TP8
    if _EXT_TP8 is None:
        _EXT_TP8 = _build_ext(
            "oneshot_mnnvl_tp8_sm103_ext",
            "oneshot_mnnvl_tp8_sm103.cu",
            arch_override=arch_override,
        )
    return _EXT_TP8


def _alloc_mnnvl_symmetric_buffer(
    nbytes: int, tp_group, device: torch.device
) -> Tuple[str, List[int], int, object]:
    """Allocate 8-rank cross-tray MNNVL symmetric buffer with multicast mapping."""
    world_size = int(tp_group.world_size)
    rank = int(tp_group.rank_in_group)
    err_symm = None
    try:
        import torch.distributed._symmetric_memory as symm_mem

        pg = getattr(tp_group, "device_group", None) or dist.group.WORLD
        if hasattr(symm_mem, "enable_symm_mem_for_group"):
            symm_mem.enable_symm_mem_for_group(pg.group_name)
        storage = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(storage, pg)
        ptrs = [int(p) for p in handle.buffer_ptrs]
        mc = int(handle.multicast_ptr or 0)
        if len(ptrs) == world_size:
            return "torch_symm_mem", ptrs, mc, (storage, handle)
        err_symm = f"len(ptrs)={len(ptrs)} != {world_size}"
    except Exception as e:
        err_symm = repr(e)

    try:
        from flashinfer.comm.mnnvl import McastGPUBuffer, TorchDistBackend

        buf = McastGPUBuffer(
            nbytes, world_size, rank, device, TorchDistBackend(group=tp_group.cpu_group)
        )
        ptrs = [int(buf.get_unicast_ptr(r)) for r in range(world_size)]
        mc = int(buf.get_multicast_ptr() or 0)
        return f"flashinfer_mcast (symm_mem note: {err_symm})", ptrs, mc, (buf,)
    except Exception as e2:
        raise RuntimeError(
            f"oneshot_ar_mhc TP8 MNNVL alloc failed: _symmetric_memory=({err_symm}), "
            f"McastGPUBuffer=({e2})"
        )


def _pick_splits_k_tp8(m: int) -> int:
    # SM103 TP8 MCAST_1SHOT split-K schedule:
    #   M<=12 -> sk16, 13<=M<=24 -> sk8, 25<=M<=32 -> sk4
    if m <= 12:
        return 16
    if m <= 24:
        return 8
    return 4


class OneshotArMhcRuntime:
    """Singleton per-rank ring and scratch buffers for fused 1-shot AR + mHC (TP2/TP4 IPC & TP8 MNNVL)."""

    def __init__(self, tp_group, max_m: int = ONESHOT_AR_MHC_MAX_M) -> None:
        self.tp_size = int(tp_group.world_size)
        self.tp_rank = int(tp_group.rank_in_group)
        self.max_m = int(max_m)
        self.ring_id = 0
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.use_pdl = is_oneshot_ar_mhc_pdl_enabled()
        self.is_tp8 = self.tp_size == 8
        self._symm_keepalive = None
        self.tp8_mode = 0
        self.tp8_backend = ""

        if self.tp_size not in (2, 4, 8):
            raise ValueError(
                f"oneshot_ar_mhc requires TP2, TP4, or TP8, got TP{self.tp_size}"
            )

        if self.is_tp8:
            self.ext = load_oneshot_mnnvl_tp8_extension()
            nbytes = int(self.ext.ring_bytes_required(self.max_m))
            backend, peer_ptrs, mcast_ptr, keepalive = _alloc_mnnvl_symmetric_buffer(
                nbytes, tp_group, self.device
            )
            self._symm_keepalive = keepalive
            self.tp8_backend = backend
            req_mode = int(os.environ.get("SGLANG_OPT_ONESHOT_AR_MHC_TP8_MODE", "0"))
            if req_mode not in (0, 1):
                req_mode = 0
            if req_mode == 0 and mcast_ptr == 0:
                logger.warning(
                    "oneshot_ar_mhc TP8: multicast_ptr==0 on %s, falling back to UNICAST_1SHOT",
                    backend,
                )
                req_mode = 1
            self.tp8_mode = req_mode
            self.ext.init_mnnvl_ring(
                self.ring_id,
                self.tp_rank,
                self.max_m,
                peer_ptrs,
                mcast_ptr,
            )
            # Barrier after sentinel fill so no peer pushes before all 8 rings are armed.
            dist.barrier(group=tp_group.cpu_group)
        else:
            self.ext = load_oneshot_ar_mhc_extension()
            local_handle = self.ext.alloc_ipc_ring_buf(
                self.ring_id, self.tp_size, self.max_m
            )
            local_bytes = local_handle.cpu().numpy().tobytes()
            gathered_bytes = [None] * self.tp_size
            dist.all_gather_object(gathered_bytes, local_bytes, group=tp_group.cpu_group)
            all_handles = [
                torch.frombuffer(bytearray(b), dtype=torch.uint8).clone()
                for b in gathered_bytes
            ]
            self.ext.init_ipc_ring(
                self.ring_id,
                self.tp_rank,
                self.tp_size,
                self.max_m,
                all_handles,
            )
            dist.barrier(group=tp_group.cpu_group)

        # Static workspace tensors (reused across all layers & CUDA-graph replays).
        self.part_ws = torch.zeros(
            (self.max_m * 32 * 32,), dtype=torch.float32, device=self.device
        )
        self.tickets = torch.zeros(
            (self.max_m,), dtype=torch.int32, device=self.device
        )
        self.row_steps = torch.zeros(
            (self.max_m,), dtype=torch.int32, device=self.device
        )

        if self.tp_rank == 0:
            if self.is_tp8:
                mode_name = "MCAST_1SHOT" if self.tp8_mode == 0 else "UNICAST_1SHOT"
                logger.info(
                    "oneshot_ar_mhc TP8 MNNVL initialized (backend=%s, mode=%s, max_m=%d, pdl=%s, defer_moe=%s)",
                    self.tp8_backend,
                    mode_name,
                    self.max_m,
                    self.use_pdl,
                    is_defer_moe_finalize_enabled(),
                )
            else:
                logger.info(
                    "oneshot_ar_mhc IPC initialized (tp=%d, max_m=%d, pdl=%s, defer_moe=%s)",
                    self.tp_size,
                    self.max_m,
                    self.use_pdl,
                    is_defer_moe_finalize_enabled(),
                )

    def supports_m(self, m: int) -> bool:
        return 1 <= m <= self.max_m

    def _alloc_outputs(self, m: int, device: torch.device):
        residual_out = torch.empty(
            (m, ONESHOT_AR_MHC_HC_MULT * ONESHOT_AR_MHC_HIDDEN),
            dtype=torch.bfloat16,
            device=device,
        )
        x_normed = torch.empty(
            (m, ONESHOT_AR_MHC_HIDDEN), dtype=torch.bfloat16, device=device
        )
        next_post = torch.empty(
            (m, ONESHOT_AR_MHC_HC_MULT), dtype=torch.float32, device=device
        )
        next_comb = torch.empty(
            (m, ONESHOT_AR_MHC_HC_MULT * ONESHOT_AR_MHC_HC_MULT),
            dtype=torch.float32,
            device=device,
        )
        return residual_out, x_normed, next_post, next_comb

    @staticmethod
    def _prep_prev(prev_post: torch.Tensor, prev_comb: torch.Tensor, m: int):
        if not prev_post.is_contiguous():
            prev_post = prev_post.contiguous()
        if not prev_comb.is_contiguous():
            prev_comb = prev_comb.contiguous()
        return prev_post, prev_comb

    def run_ar_mhc(
        self,
        *,
        x_local: torch.Tensor,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        hc_post_mult: float = ONESHOT_AR_MHC_POST_MULT,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = int(x_local.shape[0])
        res_in = residual if residual.is_contiguous() else residual.contiguous()
        prev_post, prev_comb = self._prep_prev(prev_post, prev_comb, m)
        residual_out, x_normed, next_post, next_comb = self._alloc_outputs(
            m, x_local.device
        )
        if self.is_tp8:
            self.ext.oneshot_tp8_ar_mhc_run(
                self.ring_id,
                self.tp8_mode,
                x_local.contiguous(),
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                _pick_splits_k_tp8(m),
                self.use_pdl,
                ONESHOT_AR_MHC_TP8_DEADLINE_NS,
            )
        else:
            self.ext.oneshot_ar_mhc_run(
                self.ring_id,
                x_local.contiguous(),
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                0,
                self.use_pdl,
            )
        return x_normed, residual_out, next_comb, next_post

    def run_deferred_moe_ar_mhc(
        self,
        *,
        routed_output: torch.Tensor,
        expert_weights: torch.Tensor,
        permuted_indices: torch.Tensor,
        shared_output: Optional[torch.Tensor],
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        hc_post_mult: float = ONESHOT_AR_MHC_POST_MULT,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = int(expert_weights.shape[0])
        res_in = residual if residual.is_contiguous() else residual.contiguous()
        prev_post, prev_comb = self._prep_prev(prev_post, prev_comb, m)
        residual_out, x_normed, next_post, next_comb = self._alloc_outputs(
            m, routed_output.device
        )
        shared_arg = (
            shared_output.contiguous()
            if (shared_output is not None and shared_output.numel() > 0)
            else None
        )
        if self.is_tp8:
            self.ext.oneshot_tp8_deferred_moe_ar_mhc_run(
                self.ring_id,
                self.tp8_mode,
                routed_output.contiguous(),
                expert_weights.contiguous(),
                permuted_indices.contiguous(),
                shared_arg,
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                _pick_splits_k_tp8(m),
                self.use_pdl,
                ONESHOT_AR_MHC_TP8_DEADLINE_NS,
            )
        else:
            self.ext.oneshot_deferred_moe_ar_mhc_run(
                self.ring_id,
                routed_output.contiguous(),
                expert_weights.contiguous(),
                permuted_indices.contiguous(),
                shared_arg,
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                0,
                self.use_pdl,
            )
        return x_normed, residual_out, next_comb, next_post

    def run_deferred_fp32_ar_mhc(
        self,
        *,
        moe_fp32: torch.Tensor,
        shared_output: Optional[torch.Tensor],
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        hc_post_mult: float = ONESHOT_AR_MHC_POST_MULT,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Consume & zero MegaMoE out_fp32[M, 4096] in-place + optional shared BF16 add -> AR + mHC."""
        m = int(moe_fp32.shape[0])
        res_in = residual if residual.is_contiguous() else residual.contiguous()
        prev_post, prev_comb = self._prep_prev(prev_post, prev_comb, m)
        residual_out, x_normed, next_post, next_comb = self._alloc_outputs(
            m, moe_fp32.device
        )
        shared_arg = (
            shared_output.contiguous()
            if (shared_output is not None and shared_output.numel() > 0)
            else None
        )
        if self.is_tp8:
            self.ext.oneshot_tp8_deferred_fp32_ar_mhc_run(
                self.ring_id,
                self.tp8_mode,
                moe_fp32,
                shared_arg,
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                _pick_splits_k_tp8(m),
                self.use_pdl,
                ONESHOT_AR_MHC_TP8_DEADLINE_NS,
            )
        else:
            self.ext.oneshot_deferred_fp32_ar_mhc_run(
                self.ring_id,
                moe_fp32,
                shared_arg,
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                0,
                self.use_pdl,
            )
        return x_normed, residual_out, next_comb, next_post


def init_oneshot_ar_mhc_runtime(
    tp_group, max_m: int = ONESHOT_AR_MHC_MAX_M
) -> Optional[OneshotArMhcRuntime]:
    """Collectively initialize the singleton fused 1-shot AR + mHC runtime before CUDA-graph capture."""
    global _RUNTIME
    if not is_oneshot_ar_mhc_enabled():
        return None
    if _RUNTIME is not None:
        return _RUNTIME
    if tp_group is None or int(tp_group.world_size) not in (2, 4, 8):
        return None
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return None
    _RUNTIME = OneshotArMhcRuntime(tp_group=tp_group, max_m=max_m)
    return _RUNTIME


def get_oneshot_ar_mhc_runtime() -> Optional[OneshotArMhcRuntime]:
    return _RUNTIME


def prepare_oneshot_ar_mhc_runtime() -> Optional[OneshotArMhcRuntime]:
    """Initialize the fused 1-shot AR + mHC ring once on TP2/TP4/TP8 SM103 before CUDA-graph capture."""
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    if not is_oneshot_ar_mhc_enabled():
        return None
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return None
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel

    if is_dp_attention_enabled():
        return None
    parallel = get_parallel()
    if (
        parallel.tp_size not in (2, 4, 8)
        or parallel.pp_size != 1
        or parallel.attn_cp_size != 1
    ):
        return None
    _RUNTIME = OneshotArMhcRuntime(parallel.tp_group, max_m=ONESHOT_AR_MHC_MAX_M)
    return _RUNTIME
