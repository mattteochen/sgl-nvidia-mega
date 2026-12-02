# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Low-latency helpers for GLM-5.3-Flash NVFP4 on GB300 SM103.

Independently env-gated flags (all opt-in, default off):
  SGLANG_OPT_ONESHOT_AR_MHC=1           Fused 1-shot sentinel AR + single-pass mHC (TP2/TP4/TP8, M<=32)
  SGLANG_OPT_DEFER_MOE_FINALIZE=1       Fold NVFP4 MoE finalize + shared add into fused AR + mHC
  SGLANG_OPT_FLASH_TGV_DISPATCH=1       SM103 BF16 dense & LM head TGV dispatch plan
  SGLANG_OPT_DRAFT_EXTEND_ROW_SELECT=1  Bit-exact NextN draft_extend post-attn row pruning
  SGLANG_OPT_ROW_PARALLEL_EH_PROJ=1     Row-parallel sharded NextN eh_proj (TP2/TP4)
  SGLANG_OPT_KDA_CLUSTER_VERIFY=1       SM103 KDA cluster-split verify
  SGLANG_OPT_EH_NORM_SM103=1            Dual-half SM103 EH norm (PDL off)
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.nn.functional as F

from sgl_nvidia_mega.glm5_next.ll import gemm_plan

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/ops/gemm/cutedsl_bf16_gemm.py": (
        "cutedsl_bf16_gemm",
        "use_cutedsl_bf16_gemm",
    ),
    "srt/layers/dp_attention.py": ("is_dp_attention_enabled",),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/model_executor/forward_batch_info.py": ("CaptureHiddenMode",),
    "srt/runtime_context.py": ("get_forward", "get_parallel"),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_reduce",),
}

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def opt_oneshot_ar_mhc() -> bool:
    return _env_bool("SGLANG_OPT_ONESHOT_AR_MHC", default=False)


def opt_defer_moe_finalize() -> bool:
    return _env_bool("SGLANG_OPT_DEFER_MOE_FINALIZE", default=False)


def opt_flash_tgv_dispatch() -> bool:
    return _env_bool("SGLANG_OPT_FLASH_TGV_DISPATCH", default=False)


def opt_draft_extend_row_select() -> bool:
    return _env_bool("SGLANG_OPT_DRAFT_EXTEND_ROW_SELECT", default=False)


def opt_row_parallel_eh_proj() -> bool:
    return _env_bool("SGLANG_OPT_ROW_PARALLEL_EH_PROJ", default=False)


def opt_kda_cluster_verify() -> bool:
    return _env_bool("SGLANG_OPT_KDA_CLUSTER_VERIFY", default=False)


def opt_eh_norm_sm103() -> bool:
    return _env_bool("SGLANG_OPT_EH_NORM_SM103", default=False)


# ---------------------------------------------------------------------------
# 1. Calibrated GB300 SM103 BF16 Dense & LM Head TGV Dispatch
# ---------------------------------------------------------------------------
def flash_tgv_decision(m: int, n: int, k: int) -> Optional[bool]:
    """Return True/False if SGLANG_OPT_FLASH_TGV_DISPATCH overrides (m, n, k), else None."""
    if not opt_flash_tgv_dispatch():
        return None
    return gemm_plan.tgv_decision(m, n, k)


def flash_tgv_tactic(m: int, n: int, k: int) -> Optional[int]:
    """Return calibrated SM103 TGV tactic for (m, n, k), or None for default ladder."""
    if not opt_flash_tgv_dispatch():
        return None
    return gemm_plan.tgv_tactic(m, n, k)


def compute_lm_head_with_tgv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor],
    *,
    want_fp32: bool,
) -> Optional[torch.Tensor]:
    """Optional SM103 TGV fast path for BF16 lm_head (``[M, 4096] x [N, 4096]``)."""
    if not opt_flash_tgv_dispatch():
        return None
    if (
        not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or weight.dim() != 2
        or hidden_states.stride(-1) != 1
        or weight.stride(-1) != 1
    ):
        return None
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    n = int(weight.shape[0])
    if flash_tgv_decision(m, n, k) is not True:
        return None
    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import cutedsl_bf16_gemm

    logits_bf16 = cutedsl_bf16_gemm(hidden_states, weight)
    if want_fp32:
        if (
            out is not None
            and out.dtype == torch.float32
            and out.shape == logits_bf16.shape
        ):
            out.copy_(logits_bf16)
            return out
        return logits_bf16.to(torch.float32)
    if (
        out is not None
        and out.dtype == torch.bfloat16
        and out.shape == logits_bf16.shape
    ):
        out.copy_(logits_bf16)
        return out
    return logits_bf16


# ---------------------------------------------------------------------------
# 2. Bit-Exact Draft-Extend Row-Select
# ---------------------------------------------------------------------------
def compute_draft_extend_select_index(forward_batch) -> Optional[torch.Tensor]:
    """Return 1-D select_index [bs] for draft-extend forward modes, or None."""
    if not opt_draft_extend_row_select():
        return None
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None:
        return None
    _is_de = (
        (hasattr(fm, "is_draft_extend") and fm.is_draft_extend())
        or (hasattr(fm, "is_draft_extend_v2") and fm.is_draft_extend_v2())
        or getattr(fm, "name", "") in ("DRAFT_EXTEND", "DRAFT_EXTEND_V2")
    )
    if not _is_de:
        return None
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.runtime_context import get_forward

    if is_dp_attention_enabled() or get_forward().sp_active:
        return None
    if get_attn_tp_context().input_scattered:
        return None
    if getattr(forward_batch, "capture_hidden_mode", None) != CaptureHiddenMode.LAST:
        return None
    if getattr(forward_batch, "return_logprob", False):
        return None

    spec_info = getattr(forward_batch, "spec_info", None)
    sel = getattr(spec_info, "select_index", None) if spec_info is not None else None
    if sel is None:
        sel = getattr(forward_batch, "draft_extend_select_index", None)
    if sel is None and getattr(forward_batch, "extend_seq_lens", None) is not None:
        sel = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
    return sel


# ---------------------------------------------------------------------------
# 3. Row-Parallel eh_proj (TP2 / TP4; replicated on TP8)
# ---------------------------------------------------------------------------
class RowParallelEhProjModule(torch.nn.Module):
    """Shards replicated BF16 NextN eh_proj [4096, 8192] along K across TP2 or TP4."""

    def __init__(self, orig_weight: torch.Tensor, rank: int, world_size: int) -> None:
        super().__init__()
        if orig_weight.dtype != torch.bfloat16:
            raise ValueError(
                f"eh_proj weight must remain pure BF16, got {orig_weight.dtype}"
            )
        out_dim, in_dim = orig_weight.shape
        if in_dim % world_size != 0 or (in_dim // world_size) % 8 != 0:
            raise ValueError(
                f"eh_proj shape {(out_dim, in_dim)} not cleanly shardable across TP{world_size}"
            )
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.width = in_dim // world_size
        self.col_start = self.rank * self.width
        self.col_end = self.col_start + self.width
        self.weight = torch.nn.Parameter(
            orig_weight[:, self.col_start : self.col_end].contiguous(),
            requires_grad=False,
        )

    def forward_partial(self, eh_input: torch.Tensor) -> torch.Tensor:
        x_shard = eh_input[:, self.col_start : self.col_end].contiguous()
        m, k = int(x_shard.shape[0]), int(x_shard.shape[1])
        n = int(self.weight.shape[0])
        if (
            x_shard.is_cuda
            and x_shard.dtype == torch.bfloat16
            and self.weight.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
                cutedsl_bf16_gemm,
                use_cutedsl_bf16_gemm,
            )

            if use_cutedsl_bf16_gemm(m, n, k):
                return cutedsl_bf16_gemm(x_shard, self.weight)
        return F.linear(x_shard, self.weight)

    def forward(self, eh_input: torch.Tensor) -> torch.Tensor:
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        return tensor_model_parallel_all_reduce(self.forward_partial(eh_input))


def install_row_parallel_eh_proj(draft_model) -> bool:
    """Replace draft_model.model.eh_proj with RowParallelEhProjModule after weight load."""
    if not opt_row_parallel_eh_proj():
        return False
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel

    if is_dp_attention_enabled():
        return False
    tp = get_parallel().tp_group
    if tp.world_size not in (2, 4):
        return False
    inner = getattr(draft_model, "model", None)
    eh = getattr(inner, "eh_proj", None)
    if (
        eh is None
        or isinstance(eh, RowParallelEhProjModule)
        or not hasattr(eh, "weight")
    ):
        return False
    if eh.weight.dtype != torch.bfloat16:
        return False
    if eh.weight.dim() != 2 or eh.weight.shape[1] != 2 * eh.weight.shape[0]:
        return False
    inner.eh_proj = RowParallelEhProjModule(
        eh.weight.data, tp.rank_in_group, tp.world_size
    )
    if tp.rank_in_group == 0:
        logger.info(
            "glm5_next: installed RowParallelEhProj (TP%d, weight=%s)",
            tp.world_size,
            tuple(inner.eh_proj.weight.shape),
        )
    return True
