# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SGLang integration module for SM103 cluster-split KDA verify.

Gated by environment variables:
  SGLANG_OPT_KDA_CLUSTER_VERIFY=1         Enable SM103 cluster-split KDA verify
                                          (fused f_b_proj + ReplaySSM + gated o_norm).
  SGLANG_OPT_KDA_CLUSTER_FAST_MATH=0|1    Use rcp_approx fast sigmoid (default 0: IEEE).
  SGLANG_OPT_KDA_CLUSTER_SEPARATE_RING=0|1 Index ReplaySSM rings by scratch_rows.
  SGLANG_OPT_KDA_VERIFY_FUSED_ONORM=1     Enable fused o_norm handoff on verify for ALL
                                          H_local in {8, 16, 32, 64} (including fall-through).

Design:
  - When cluster-split KDA is active and select_verify_schedule(H, B_req, Q) returns C in {2, 4, 8}:
      1. Glm5NextLinearAttention skips f_b_proj and runs ONLY g_b_proj(g_a) -> onorm_g.
      2. PreparedGlmKdaVerify fuses f_b_proj (warp 4 MMA) + conv1d + KDA recurrence +
         ReplaySSM ring writes + gated RMSNorm in a single cluster-split kernel launch.
  - When B_req is large (select_verify_schedule returns None -> C=1) or non-ReplaySSM /
    ragged / prefill:
      Automatically falls through to stock fused_fg_b_proj + fused_kda_decode_mtp_dspark
      with APPLY_ONORM=True for all H_local in {8, 16, 32, 64}.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .verify import PreparedGlmKdaVerify, select_verify_schedule

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/ops/attention/kda_decode_mtp.py": ("fused_kda_decode_mtp_dspark",),
}

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def glm53_kda_cluster_verify_enabled() -> bool:
    return _env_flag("SGLANG_OPT_KDA_CLUSTER_VERIFY", default=False)


def glm53_kda_cluster_fast_math() -> bool:
    return _env_flag("SGLANG_OPT_KDA_CLUSTER_FAST_MATH", default=False)


def glm53_kda_verify_fused_onorm_enabled() -> bool:
    return _env_flag(
        "SGLANG_OPT_KDA_VERIFY_FUSED_ONORM",
        default=glm53_kda_cluster_verify_enabled(),
    )


def _is_sm103(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) == (10, 3)


class KdaClusterVerifyRouter:
    """Per-layer router bridging Glm5NextLinearAttention + KDAAttnBackend to KdaClusterSplit.

    Zero-copy with NVFP4 qkv_proj and fused_bfg_a_proj:
      - f_b_weight = fused_fg_b_proj.weight[0] (BF16 [D, 128], contiguous)
      - g_b_weight = fused_fg_b_proj.weight[1] (BF16 [D, 128], contiguous)
    """

    def __init__(
        self,
        *,
        conv_weight: torch.Tensor,
        f_b_weight: torch.Tensor,
        g_b_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        lower_bound: float = -5.0,
        eps: float = 1e-5,
        conv_dim_first: bool = False,
        gate_mode: int = 0,
        fast_math: Optional[bool] = None,
        separate_ring_index: Optional[bool] = None,
    ):
        self.heads = int(a_log.numel())
        self.head_dim = 128
        self.dim = self.heads * self.head_dim
        self.lower_bound = float(lower_bound)
        self.eps = float(eps)
        self.g_b_weight = g_b_weight.detach().contiguous()
        self.f_b_weight = f_b_weight.detach().contiguous()
        self.onorm_weight_fp32 = norm_weight.detach().float().contiguous()
        self.conv_weights_2d = (
            conv_weight.detach().squeeze(1).contiguous()
            if conv_weight.ndim == 3
            else conv_weight.detach().contiguous()
        )
        self.a_log_1d = a_log.detach().reshape(-1).contiguous()
        self.dt_bias_1d = dt_bias.detach().reshape(-1).contiguous()

        self.fast_math = (
            glm53_kda_cluster_fast_math() if fast_math is None else bool(fast_math)
        )
        self.separate_ring_index = (
            _env_flag("SGLANG_OPT_KDA_CLUSTER_SEPARATE_RING", default=False)
            if separate_ring_index is None
            else bool(separate_ring_index)
        )
        self.executor = PreparedGlmKdaVerify(
            conv_weight=conv_weight,
            f_b_weight=self.f_b_weight,
            a_log=self.a_log_1d,
            dt_bias=self.dt_bias_1d,
            norm_weight=self.onorm_weight_fp32,
            lower_bound=self.lower_bound,
            eps=self.eps,
            conv_dim_first=conv_dim_first,
            gate_mode=gate_mode,
            fast_math=self.fast_math,
            separate_ring_index=self.separate_ring_index,
            zero_slot_valid=True,
        )

    def can_use_cluster(
        self,
        *,
        requests: int,
        queries: int,
        replayssm_on: bool,
        ragged: bool = False,
        device: Optional[torch.device] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Return cluster schedule if KdaClusterSplit should handle this verify step, else None."""
        if not replayssm_on or ragged:
            return None
        dev = device or self.dt_bias_1d.device
        if not _is_sm103(dev):
            return None
        return select_verify_schedule(self.heads, requests, queries, dev)

    def forward_verify(
        self,
        *,
        mixed_qkv: torch.Tensor,
        f_a: torch.Tensor,
        g_a: torch.Tensor,
        beta: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_slots: torch.Tensor,
        scratch_rows: torch.Tensor,
        conv_window: torch.Tensor,
        rings: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        query_width: int,
        force_schedule: Optional[Tuple[int, ...]] = None,
        allow_cluster: bool = True,
    ) -> Tuple[torch.Tensor, str]:
        """Execute verify via KdaClusterSplit (when C>=2) or fall through to kda_decode_mtp + onorm.

        Returns:
            (out_2d [M, D] BF16, backend_tag)
        """
        total_tokens = mixed_qkv.shape[0]
        requests = total_tokens // query_width

        schedule = (
            force_schedule
            if force_schedule is not None
            else (
                self.can_use_cluster(
                    requests=requests,
                    queries=query_width,
                    replayssm_on=True,
                    ragged=False,
                    device=mixed_qkv.device,
                )
                if allow_cluster
                else None
            )
        )

        if schedule is not None:
            # Cluster-split path: skip f_b_proj completely; run only g_b_proj for onorm_g.
            onorm_g = F.linear(g_a, self.g_b_weight)
            out = self.executor.run(
                mixed_qkv,
                f_a,
                beta,
                onorm_g,
                conv_state=conv_state,
                ssm_state=ssm_state,
                state_slots=state_slots,
                scratch_rows=scratch_rows,
                conv_window=conv_window,
                rings=rings,
                query_width=query_width,
                schedule=schedule,
            )
            return out, f"kda_cluster_c{schedule[3]}"

        # Fall-through path (C=1 at large B_req): fused_kda_decode_mtp_dspark + fused o_norm!
        from sglang.kernels.ops.attention.kda_decode_mtp import (
            fused_kda_decode_mtp_dspark,
        )

        forget_gate = F.linear(f_a, self.f_b_weight)
        onorm_g = F.linear(g_a, self.g_b_weight)

        h = self.heads
        d = self.dim
        x_q, x_k, x_v = mixed_qkv.split([d, d, d], dim=-1)
        x_q = x_q.reshape(1, total_tokens, h, 128)
        x_k = x_k.reshape(1, total_tokens, h, 128)
        x_v = x_v.reshape(1, total_tokens, h, 128)
        w_q, w_k, w_v = self.conv_weights_2d.split([d, d, d], dim=0)
        cs_q, cs_k, cs_v = conv_state.split([d, d, d], dim=-1)
        cs_q, cs_k, cs_v = cs_q.transpose(-1, -2), cs_k.transpose(-1, -2), cs_v.transpose(-1, -2)
        ic_t = conv_window.transpose(-1, -2)
        ic_q, ic_k, ic_v = ic_t.split([d, d, d], dim=-2)
        beta_3d = beta.unsqueeze(0) if beta.ndim == 2 else beta

        extra_kw = {}
        if self.separate_ring_index:
            extra_kw["replayssm_ring_indices"] = scratch_rows[:requests]

        out_4d = fused_kda_decode_mtp_dspark(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=forget_gate.reshape(1, total_tokens, h, 128),
            beta=beta_3d,
            A_log=self.a_log_1d,
            dt_bias=self.dt_bias_1d,
            recurrent_state=ssm_state,
            intermediate_ssm=None,
            intermediate_state_indices=scratch_rows[:requests],
            intermediate_conv_q=ic_q,
            intermediate_conv_k=ic_k,
            intermediate_conv_v=ic_v,
            ssm_state_indices=state_slots[:requests],
            cu_seqlens=cu_seqlens,
            lower_bound=self.lower_bound,
            scale=128**-0.5,
            replayssm_rawv=rings[0],
            replayssm_rawk=rings[1],
            replayssm_g=rings[2],
            replayssm_beta=rings[3],
            onorm_gate=onorm_g.reshape(1, total_tokens, h, 128),
            onorm_weight=self.onorm_weight_fp32,
            onorm_eps=self.eps,
            **extra_kw,
        )
        return out_4d.reshape(total_tokens, d), "kda_decode_mtp_fused_onorm"


def attach_to_glm5_next_layer(linear_attn_module) -> Optional[KdaClusterVerifyRouter]:
    """Attach a KdaClusterVerifyRouter and fix verify o_norm metadata on a Glm5NextLinearAttention.

    Safe to call right after model weight loading (does not mutate sglang/ source files):
      1. Populates ``layer._k3_fused_decode_args`` (specifically index 5=onorm_weight fp32,
         index 6=onorm_eps) for ALL local_num_heads in {8, 16, 32, 64} so even the C=1
         fall-through to ``kda_decode_mtp`` runs with ``APPLY_ONORM=True``.
      2. Builds and stashes ``linear_attn_module._kda_cluster_router`` when
         ``SGLANG_OPT_KDA_CLUSTER_VERIFY=1`` and running on SM103.
    """
    layer = linear_attn_module.attn
    norm_w = linear_attn_module.o_norm.weight.data.float().contiguous()
    norm_eps = float(linear_attn_module.o_norm.eps)

    # Always ensure verify fused o_norm metadata is available for H in {8, 16, 32, 64}.
    if getattr(layer, "_k3_fused_decode_args", None) is None:
        seg = linear_attn_module.local_num_heads * linear_attn_module.head_dim
        wt = layer.conv_weights.t()
        conv_bias = (
            layer.bias.float().contiguous()
            if layer.bias is not None
            else torch.zeros(3 * seg, dtype=torch.float32, device=wt.device)
        )
        layer._k3_fused_decode_args = (
            wt[:, :seg].contiguous(),
            wt[:, seg : 2 * seg].contiguous(),
            wt[:, 2 * seg :].contiguous(),
            conv_bias,
            layer.A_log.detach().reshape(-1),
            norm_w,
            norm_eps,
        )

    if not glm53_kda_cluster_verify_enabled():
        return None
    if not _is_sm103(layer.dt_bias.device):
        return None

    if hasattr(linear_attn_module, "fused_fg_b_proj"):
        f_b_w = linear_attn_module.fused_fg_b_proj.weight[0]
        g_b_w = linear_attn_module.fused_fg_b_proj.weight[1]
    else:
        f_b_w = linear_attn_module.f_b_proj.weight
        g_b_w = linear_attn_module.g_b_proj.weight

    router = KdaClusterVerifyRouter(
        conv_weight=linear_attn_module.qkv_conv1d.weight,
        f_b_weight=f_b_w,
        g_b_weight=g_b_w,
        a_log=linear_attn_module.A_log,
        dt_bias=linear_attn_module.dt_bias,
        norm_weight=norm_w,
        lower_bound=float(layer.lower_bound),
        eps=norm_eps,
        conv_dim_first=False,
    )
    linear_attn_module._kda_cluster_router = router
    layer._kda_cluster_router = router
    return router
