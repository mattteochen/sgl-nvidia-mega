# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Live HookRegistry wiring for GLM-5.3-Flash SM103 slots.

Hooks are registered only when ``BuiltGlm5Next.build`` or
``BuiltGlm5NextDraft._build`` runs under ``--enable-nvidia-megakernel``.
Nothing is registered at plugin import or ``plugin.register()`` time.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from typing import Any, Optional

import torch
import torch.nn.functional as F

from sgl_nvidia_mega.glm5_next.ll import gemm_plan
from sgl_nvidia_mega.glm5_next.sm103.draft.eh_norm_sm103 import (
    eh_norm_sm103_supported,
    fused_eh_norm_sm103,
)
from sgl_nvidia_mega.glm5_next.sm103.draft.helpers import (
    compute_draft_extend_select_index,
    compute_lm_head_with_tgv,
)
from sgl_nvidia_mega.glm5_next.sm103.mhc.api import (
    ONESHOT_AR_MHC_POST_MULT,
    get_oneshot_ar_mhc_runtime,
)
from sgl_nvidia_mega.glm5_next.sm103.moe.mega_moe_flash_runtime import (
    MegaFp32DeferredFinalize,
    can_precheck_mega_nvfp4_moe,
    can_run_mega_nvfp4_moe,
    get_mega_moe_flash_runtime,
    get_routing_bias,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/ops/gemm/cutedsl_bf16_gemm.py": (
        "_pick_tactic",
        "use_cutedsl_bf16_gemm",
    ),
    "kernels/ops/layernorm/fused_eh_norm.py": ("fused_eh_norm",),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_reduce",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
    "srt/layers/attention/linear/kda_backend.py": (
        "KDAAttnBackend",
        "_forward_target_verify",
    ),
    "srt/layers/attention/linear/utils.py": (
        "select_verify_intermediate_state_indices",
    ),
    "srt/layers/cp/interleave.py": (
        "cp_interleave_to_sequence_order",
        "cp_sequence_to_interleave_order",
    ),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/output.py": ("DeferredFinalize",),
    "srt/layers/layer_boundary/prepare.py": ("AttentionInputs",),
    "srt/layers/layer_boundary/residual/batch.py": ("stream_of",),
    "srt/layers/layer_boundary/stage.py": ("StageBoundary", "finish"),
    "srt/layers/logits_processor.py": (
        "LogitsProcessor",
        "_compute_lm_head",
        "_get_pruned_states",
        "should_apply_lm_head_quant_method",
    ),
    "srt/layers/moe/topk.py": ("TopKOutputFormat",),
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "forward_normal",
        "forward_normal_dual_stream",
    ),
    "srt/models/glm5_next.py": (
        "Glm5NextDecoderLayer",
        "Glm5NextLinearAttention",
        "forward",
    ),
    "srt/runtime_context.py": ("get_exec", "get_forward"),
}

logger = logging.getLogger(__name__)

_INSTALLED_TARGETS: set[str] = set()
_ACTIVE_SLOTS: set[str] = set()
_INVOCATION_COUNTS: dict[str, int] = {}
_LOGGED_FIRST_USE: set[str] = set()
_DEFERRED_FFN: Optional[tuple[int, Any, Any]] = None


def _is_rank0() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def _record_invocation(name: str) -> None:
    _INVOCATION_COUNTS[name] = _INVOCATION_COUNTS.get(name, 0) + 1
    if name not in _LOGGED_FIRST_USE:
        _LOGGED_FIRST_USE.add(name)
        if _is_rank0():
            logger.info("NVIDIA megakernel: GLM-5.3-Flash slot engaged: %s", name)


def slot_invocation_counts() -> dict[str, int]:
    """Return per-slot live invocation counts since build()."""
    return dict(_INVOCATION_COUNTS)


def reset_runtime_state() -> None:
    """Reset runtime hook bookkeeping (intended for unit tests)."""
    global _DEFERRED_FFN
    _INSTALLED_TARGETS.clear()
    _ACTIVE_SLOTS.clear()
    _INVOCATION_COUNTS.clear()
    _LOGGED_FIRST_USE.clear()
    _DEFERRED_FFN = None


def _register_once(target: str, fn) -> None:
    if target in _INSTALLED_TARGETS:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(target, fn, HookType.AROUND)
    _INSTALLED_TARGETS.add(target)


def _apply_registered_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry

    HookRegistry.apply_hooks()


# ---------------------------------------------------------------------------
# Slot 1: moe_flash (Nvfp4MoeSmallM_Flash, M <= 16)
# ---------------------------------------------------------------------------
def _launch_mega_moe_fp32(
    rt: Any,
    moe_module: Any,
    hidden_states: torch.Tensor,
    topk_output: Any,
    router_logits: Optional[torch.Tensor],
) -> torch.Tensor:
    from sglang.srt.layers.moe.topk import TopKOutputFormat

    if topk_output.format == TopKOutputFormat.BYPASSED:
        logits = (
            router_logits
            if router_logits is not None
            else getattr(topk_output, "router_logits", None)
        )
        return rt.launch_moe_to_fp32(
            layer=moe_module.experts,
            hidden_states=hidden_states,
            router_logits=logits,
            routing_bias=get_routing_bias(moe_module),
            routed_scaling_factor=float(moe_module.routed_scaling_factor),
        )
    topk = getattr(moe_module, "topk", None)
    tc = getattr(topk, "topk_config", None) if topk is not None else None
    fused_in_topk = bool(getattr(tc, "apply_routed_scaling_factor_on_output", False))
    std_scale = 1.0 if fused_in_topk else float(moe_module.routed_scaling_factor)
    return rt.launch_moe_to_fp32(
        layer=moe_module.experts,
        hidden_states=hidden_states,
        router_logits=None,
        routing_bias=None,
        routed_scaling_factor=std_scale,
        topk_ids=topk_output.topk_ids,
        topk_weights=topk_output.topk_weights,
    )


def _run_mega_moe_flash(
    self,
    hidden_states: torch.Tensor,
    gemm_output_zero_allocator: Any,
    *,
    use_dual_stream: bool,
    skip_shared_experts: bool,
    topk_output: Any,
    router_logits: Optional[torch.Tensor] = None,
) -> Any:
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )
    from sglang.srt.runtime_context import get_forward

    rt = get_mega_moe_flash_runtime()
    assert rt is not None
    m = int(hidden_states.shape[0])
    has_shared_output = (
        not skip_shared_experts
        and m > 0
        and getattr(self, "num_fused_shared_experts", 0) == 0
        and getattr(self, "shared_experts", None) is not None
    )
    current_stream = torch.cuda.current_stream()

    if (
        use_dual_stream
        and has_shared_output
        and getattr(self, "alt_stream", None) is not None
    ):
        self.alt_stream.wait_stream(current_stream)
        out_fp32 = _launch_mega_moe_fp32(
            rt, self, hidden_states, topk_output, router_logits
        )
        with torch.cuda.stream(self.alt_stream):
            shared_output = self._forward_shared_experts(
                hidden_states, gemm_output_zero_allocator
            )
        current_stream.wait_stream(self.alt_stream)
    else:
        out_fp32 = _launch_mega_moe_fp32(
            rt, self, hidden_states, topk_output, router_logits
        )
        shared_output = (
            self._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
            if has_shared_output
            else None
        )

    _record_invocation("moe_flash")
    shared_tp1 = bool(getattr(self, "_shared_expert_tp1", False))

    if has_shared_output and not shared_tp1 and get_forward().defer_moe_finalize:
        reduce_results = bool(self.reduce_results)

        def _finish_deferred(
            _rt=rt,
            _fp32=out_fp32,
            _sh=shared_output,
            _reduce=reduce_results,
        ) -> torch.Tensor:
            out = _rt.finalize_fp32_to_bf16(_fp32, _sh)
            if _reduce:
                out = tensor_model_parallel_all_reduce(out)
            return out

        return MegaFp32DeferredFinalize(
            out_fp32=out_fp32,
            gated_shared_output=shared_output,
            m=m,
            finish=_finish_deferred,
        )

    final_hidden_states = rt.finalize_fp32_to_bf16(
        out_fp32, None if shared_tp1 else shared_output
    )
    if self.reduce_results:
        final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
    if (
        shared_tp1
        and shared_output is not None
        and (
            self.reduce_results
            or (
                hasattr(self, "_adds_replicated_output")
                and self._adds_replicated_output()
            )
        )
    ):
        final_hidden_states = final_hidden_states + shared_output
    return final_hidden_states


def _around_moe_forward_dual_stream(
    original,
    self,
    hidden_states: torch.Tensor,
    gemm_output_zero_allocator: Any = None,
    *args,
    **kwargs,
):
    if (
        "moe_flash" not in _ACTIVE_SLOTS
        or not getattr(self, "_glm5_next_moe_flash", False)
        or getattr(self, "is_hash", False)
        or kwargs.get("num_token_non_padded") is not None
        or kwargs.get("use_vision_topk", False)
        or kwargs.get("return_moe_output", False)
        or kwargs.get("leave_output_sum", False)
        or not can_precheck_mega_nvfp4_moe(self, hidden_states)
    ):
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    from sglang.srt.runtime_context import get_forward

    router_logits = self.gate(hidden_states, gemm_output_zero_allocator)
    if get_forward().flashinfer_trtllm_bypass:
        topk_output = self.topk.forward_cuda(hidden_states, router_logits)
    else:
        topk_output = self.topk(hidden_states, router_logits)

    if not can_run_mega_nvfp4_moe(self, hidden_states, topk_output):
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    return _run_mega_moe_flash(
        self,
        hidden_states,
        gemm_output_zero_allocator,
        use_dual_stream=True,
        skip_shared_experts=False,
        topk_output=topk_output,
        router_logits=router_logits,
    )


def _around_moe_forward_normal(
    original,
    self,
    hidden_states: torch.Tensor,
    gemm_output_zero_allocator: Any = None,
    *args,
    **kwargs,
):
    if (
        "moe_flash" not in _ACTIVE_SLOTS
        or not getattr(self, "_glm5_next_moe_flash", False)
        or getattr(self, "is_hash", False)
        or kwargs.get("num_token_non_padded") is not None
        or kwargs.get("use_vision_topk", False)
        or kwargs.get("return_moe_output", False)
        or kwargs.get("leave_output_sum", False)
        or not can_precheck_mega_nvfp4_moe(self, hidden_states)
    ):
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    router_logits = self.gate(hidden_states, gemm_output_zero_allocator)
    topk_output = self.topk(hidden_states, router_logits)
    if not can_run_mega_nvfp4_moe(self, hidden_states, topk_output):
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    return _run_mega_moe_flash(
        self,
        hidden_states,
        gemm_output_zero_allocator,
        use_dual_stream=False,
        skip_shared_experts=bool(kwargs.get("skip_shared_experts", False)),
        topk_output=topk_output,
        router_logits=router_logits,
    )


# ---------------------------------------------------------------------------
# Slot 2: oneshot_ar_mhc (fused 1-shot sentinel AR + single-pass mHC, M <= 32)
# ---------------------------------------------------------------------------
def _stash_deferred_ffn(stream: Any, prev_mhc_state: Any, owed: Any) -> None:
    global _DEFERRED_FFN
    _DEFERRED_FFN = (id(stream), prev_mhc_state, owed)


def _pop_deferred_ffn(stream: Any) -> Optional[tuple[Any, Any]]:
    global _DEFERRED_FFN
    if _DEFERRED_FFN is None or _DEFERRED_FFN[0] != id(stream):
        return None
    _, prev_mhc_state, owed = _DEFERRED_FFN
    _DEFERRED_FFN = None
    return prev_mhc_state, owed


def _materialize_deferred_ffn(stream: Any, prev_mhc_state: Any, owed: Any) -> None:
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )
    from sglang.srt.layers.layer_boundary.output import DeferredFinalize

    if isinstance(owed, DeferredFinalize):
        completed = owed.complete()
    else:
        partial = owed.partial if hasattr(owed, "partial") else owed
        completed = tensor_model_parallel_all_reduce(partial)
    stream.residual = prev_mhc_state.apply_post(completed, stream.residual)
    prev_mhc_state.clear_coefficients()


def _is_moe_deferred(owed: Any) -> bool:
    from sglang.srt.layers.layer_boundary.output import DeferredFinalize

    return (
        isinstance(owed, DeferredFinalize)
        and hasattr(owed, "routed_output")
        and hasattr(owed, "expert_weights")
        and hasattr(owed, "permuted_indices")
    )


def _owed_num_tokens(owed: Any, fallback: torch.Tensor) -> int:
    if isinstance(owed, MegaFp32DeferredFinalize):
        return int(owed.m)
    if _is_moe_deferred(owed):
        return int(owed.m)
    if hasattr(owed, "partial") and isinstance(owed.partial, torch.Tensor):
        return int(owed.partial.shape[0])
    if isinstance(owed, torch.Tensor):
        return int(owed.shape[0])
    return int(fallback.shape[0])


def _around_glm5_next_decoder_layer_forward(
    original,
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: Any,
    zero_allocator: Any = None,
    gemm_output_zero_allocator: Any = None,
    prev_topk_indices: Optional[torch.Tensor] = None,
    capture_output: Any = None,
):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.layers.layer_boundary.prepare import AttentionInputs
    from sglang.srt.layers.layer_boundary.residual.batch import stream_of
    from sglang.srt.runtime_context import get_exec, get_forward

    stream = stream_of(forward_batch)
    deferred = _pop_deferred_ffn(stream)

    rt = get_oneshot_ar_mhc_runtime()
    my_mhc_state = getattr(self, "_glm5_next_mhc_state", None)
    uses_rt = getattr(self.ffn_boundary, "uses_row_transport", None)
    eligible = (
        "oneshot_ar_mhc" in _ACTIVE_SLOTS
        and getattr(self, "_glm5_next_oneshot_mhc", False)
        and rt is not None
        and my_mhc_state is not None
        and capture_output is None
        and not get_forward().sp_active
        and not get_attn_tp_context().input_scattered
        and not is_batch_invariant_mode_enabled()
        and not get_exec().comm.enable_quant_communications
        and not (uses_rt is not None and uses_rt(forward_batch))
    )
    if eligible:
        m = (
            _owed_num_tokens(deferred[1], hidden_states)
            if deferred is not None
            else int(hidden_states.shape[0])
        )
        eligible = rt.supports_m(m)

    if not eligible:
        if deferred is not None:
            _materialize_deferred_ffn(stream, deferred[0], deferred[1])
            hidden_states = stream.residual
        return original(
            self,
            positions,
            hidden_states,
            forward_batch,
            zero_allocator=zero_allocator,
            gemm_output_zero_allocator=gemm_output_zero_allocator,
            prev_topk_indices=prev_topk_indices,
            capture_output=capture_output,
        )

    # 1. FFN(L-1) -> Attn(L) boundary.
    if deferred is not None:
        prev_mhc_state, owed = deferred
        boundary_kw = dict(
            residual=stream.residual,
            prev_post=prev_mhc_state.h_post,
            prev_comb=prev_mhc_state.h_res,
            hc_fn=self.hc_attn_fn,
            hc_scale=self.hc_attn_scale,
            hc_base=self.hc_attn_base,
            norm_weight=self.input_layernorm.weight.data,
            rms_eps=self.config.rms_norm_eps,
            hc_eps=self.config.hc_eps,
            norm_eps=self.input_layernorm.variance_epsilon,
            hc_post_mult=ONESHOT_AR_MHC_POST_MULT,
        )
        if isinstance(owed, MegaFp32DeferredFinalize):
            x_normed, residual_out, next_comb, next_post = rt.run_deferred_fp32_ar_mhc(
                moe_fp32=owed.out_fp32[: owed.m],
                shared_output=owed.gated_shared_output,
                **boundary_kw,
            )
        elif _is_moe_deferred(owed):
            x_normed, residual_out, next_comb, next_post = rt.run_deferred_moe_ar_mhc(
                routed_output=owed.routed_output,
                expert_weights=owed.expert_weights,
                permuted_indices=owed.permuted_indices,
                shared_output=owed.gated_shared_output,
                **boundary_kw,
            )
        else:
            x_local = owed.partial if hasattr(owed, "partial") else owed
            x_normed, residual_out, next_comb, next_post = rt.run_ar_mhc(
                x_local=x_local,
                **boundary_kw,
            )
        _record_invocation("oneshot_ar_mhc")
        prev_mhc_state.clear_coefficients()
        my_mhc_state.h_res = next_comb
        my_mhc_state.h_post = next_post
        stream.residual = residual_out
        hidden_states = x_normed
        qkv_latent_func = self.attn_boundary.plan.qkv_latent_func
        if qkv_latent_func is not None:
            get_attn_tp_context().set_attn_inputs(
                AttentionInputs(hidden_states, forward_batch, qkv_latent_func)
            )
    else:
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, capture=capture_output
        )

    # 2. Attention stage (returns unreduced TP partial).
    attn_out, topk_indices = self._run_attn(
        positions=positions,
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        zero_allocator=zero_allocator,
        input_on_attn_tp_slices=self.attn_boundary.input_on_attn_tp_slices,
        prev_topk_indices=prev_topk_indices,
    )
    get_attn_tp_context().clear_attn_inputs()

    # 3. Attn(L) -> FFN(L) boundary.
    attn_local = attn_out.partial if hasattr(attn_out, "partial") else attn_out
    x_normed, residual_out, next_comb, next_post = rt.run_ar_mhc(
        x_local=attn_local,
        residual=stream.residual,
        prev_post=my_mhc_state.h_post,
        prev_comb=my_mhc_state.h_res,
        hc_fn=self.hc_ffn_fn,
        hc_scale=self.hc_ffn_scale,
        hc_base=self.hc_ffn_base,
        norm_weight=self.post_attention_layernorm.weight.data,
        rms_eps=self.config.rms_norm_eps,
        hc_eps=self.config.hc_eps,
        norm_eps=self.post_attention_layernorm.variance_epsilon,
        hc_post_mult=ONESHOT_AR_MHC_POST_MULT,
    )
    _record_invocation("oneshot_ar_mhc")
    my_mhc_state.h_res = next_comb
    my_mhc_state.h_post = next_post
    stream.residual = residual_out

    # 4. FFN stage.
    is_last = bool(self.ffn_boundary.plan.terminal)
    mlp_alloc = gemm_output_zero_allocator if hasattr(self.mlp, "experts") else None
    with get_forward().scoped(defer_moe_finalize=not is_last):
        mlp_out = self.mlp(x_normed, forward_batch, mlp_alloc)

    if not is_last:
        _stash_deferred_ffn(stream, my_mhc_state, mlp_out)
        return (stream.residual, topk_indices)

    hidden_states = self.ffn_boundary.finish(mlp_out, forward_batch)
    return (hidden_states, topk_indices)


# ---------------------------------------------------------------------------
# Slot 3: kda_cluster (SM103 CTA-cluster KDA verify)
# ---------------------------------------------------------------------------
def _around_glm5_next_linear_attn_forward(
    original,
    self,
    hidden_states: torch.Tensor,
    forward_batch: Any,
    **kwargs,
):
    router = getattr(self, "_kda_cluster_router", None)
    if (
        "kda_cluster" not in _ACTIVE_SLOTS
        or router is None
        or forward_batch.forward_mode.is_idle()
        or not forward_batch.forward_mode.is_target_verify()
        or getattr(forward_batch, "ragged_verify_layout", None) is not None
        or getattr(forward_batch, "spec_info", None) is None
        or not hasattr(self, "fused_fg_b_proj")
    ):
        return original(self, hidden_states, forward_batch, **kwargs)

    from sglang.srt.layers.cp.interleave import (
        cp_interleave_to_sequence_order,
        cp_sequence_to_interleave_order,
    )
    from sglang.srt.runtime_context import get_exec

    if not bool(get_exec().mamba.enable_linear_replayssm_spec):
        return original(self, hidden_states, forward_batch, **kwargs)

    q_w = int(forward_batch.spec_info.draft_token_num)
    b_req = int(forward_batch.batch_size)
    if (
        router.can_use_cluster(
            requests=b_req,
            queries=q_w,
            replayssm_on=True,
            ragged=False,
            device=hidden_states.device,
        )
        is None
    ):
        return original(self, hidden_states, forward_batch, **kwargs)

    gathered_rows = hidden_states.shape[0]
    hidden_states = cp_interleave_to_sequence_order(hidden_states, forward_batch)

    if getattr(self, "do_fuse_qkvbfg", False):
        fused_states = self.fused_qkvbfg_a_proj(hidden_states)
        mixed_qkv, beta, fg_a_states = torch.split(
            fused_states, self.split_sizes, dim=-1
        )
    else:
        mixed_qkv, _ = self.qkv_proj(hidden_states)
        fused_states = self.fused_bfg_a_proj(hidden_states)
        beta, fg_a_states = torch.split(fused_states, self.bfg_split_sizes, dim=-1)

    f_a = fg_a_states[:, : self.head_dim].contiguous()
    g_a = fg_a_states[:, self.head_dim :].contiguous()

    self.attn._kda_cluster_inputs = (router, f_a, g_a)
    self.attn._kda_cluster_consumed = False
    try:
        core_attn_out = self.attn(
            forward_batch,
            mixed_qkv=mixed_qkv,
            a=f_a.unsqueeze(0),
            b=beta.unsqueeze(0),
        )
    finally:
        self.attn._kda_cluster_inputs = None

    if not getattr(self.attn, "_kda_cluster_consumed", False):
        g_proj_states = F.linear(g_a, router.g_b_weight)
        norm_gate = g_proj_states.unflatten(-1, (-1, self.head_dim))
        core_attn_out = self.o_norm(core_attn_out, norm_gate)
    core_attn_out = core_attn_out.squeeze(0).flatten(-2)
    return cp_sequence_to_interleave_order(
        self.o_proj(core_attn_out)[0], forward_batch, gathered_rows
    )


def _around_kda_forward_target_verify(
    original,
    self,
    layer: Any,
    forward_batch: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
):
    k3_in = getattr(layer, "_kda_cluster_inputs", None)
    if "kda_cluster" not in _ACTIVE_SLOTS or k3_in is None:
        return original(self, layer, forward_batch, mixed_qkv, a, b)

    router, f_a, g_a = k3_in
    seq_len = int(mixed_qkv.shape[0])
    if seq_len == 0:
        return mixed_qkv.new_empty((1, 0, layer.num_v_heads, layer.head_v_dim))

    from sglang.srt.layers.attention.linear.utils import (
        select_verify_intermediate_state_indices,
    )

    fm = self.forward_metadata
    mamba_cache_params = self.state_layer_cache(layer.layer_id)
    replayssm_rawv = getattr(mamba_cache_params, "replayssm_rawv", None)
    ragged_layout = getattr(forward_batch, "ragged_verify_layout", None)
    request_ring = bool(
        self.state_pool is not None and self.state_pool.replayssm_request_ring
    )
    draft_token_num = int(forward_batch.spec_info.draft_token_num)

    if (
        replayssm_rawv is not None
        and ragged_layout is None
        and not request_ring
        and fm.retrieve_parent_token is None
        and draft_token_num > 0
        and seq_len % draft_token_num == 0
    ):
        num_req = seq_len // draft_token_num
        cache_indices = fm.mamba_cache_indices
        query_start_loc = fm.query_start_loc
        intermediate_state_indices = select_verify_intermediate_state_indices(
            self.verify_intermediate_state_indices,
            forward_batch.req_pool_indices,
            lambda: cache_indices[: query_start_loc.shape[0] - 1] >= 0,
            self.req_to_token_pool.size,
        )
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        rings = (
            replayssm_rawv,
            mamba_cache_params.replayssm_rawk,
            mamba_cache_params.replayssm_g,
            mamba_cache_params.replayssm_beta,
        )
        out_2d, _ = router.forward_verify(
            mixed_qkv=mixed_qkv,
            f_a=f_a[:seq_len],
            g_a=g_a[:seq_len],
            beta=b,
            conv_state=conv_states,
            ssm_state=ssm_states,
            state_slots=cache_indices[:num_req],
            scratch_rows=intermediate_state_indices[:num_req],
            conv_window=mamba_cache_params.intermediate_conv_window[0],
            rings=rings,
            cu_seqlens=query_start_loc,
            query_width=draft_token_num,
        )
        layer._kda_cluster_consumed = True
        _record_invocation("kda_cluster")
        return out_2d.view(1, seq_len, layer.num_v_heads, layer.head_v_dim)

    a_full = F.linear(f_a[:seq_len], router.f_b_weight).unsqueeze(0)
    return original(self, layer, forward_batch, mixed_qkv, a_full, b)


# ---------------------------------------------------------------------------
# Slot 4: gemm_tgv (calibrated SM103 BF16 TGV / cuBLAS dispatch, M <= 64)
# ---------------------------------------------------------------------------
def _around_use_cutedsl_bf16_gemm(original, m: int, n: int, k: int) -> bool:
    if "gemm_tgv" in _ACTIVE_SLOTS:
        dec = gemm_plan.tgv_decision(m, n, k)
        if dec is not None:
            if dec:
                _record_invocation("gemm_tgv")
            return dec
    return original(m, n, k)


def _around_pick_tactic(original, m: int, n: int, k: int) -> int:
    if "gemm_tgv" in _ACTIVE_SLOTS:
        tactic = gemm_plan.tgv_tactic(m, n, k)
        if tactic is not None:
            return tactic
    return original(m, n, k)


def _around_compute_lm_head(
    original,
    self,
    hidden_states: torch.Tensor,
    lm_head: Any,
    embedding_bias: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        "gemm_tgv" in _ACTIVE_SLOTS
        and embedding_bias is None
        and self.rl_on_policy_target is None
    ):
        from sglang.srt.layers.logits_processor import (
            should_apply_lm_head_quant_method,
        )

        quant_method = getattr(lm_head, "quant_method", None)
        if (
            hasattr(lm_head, "weight")
            and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
            and not should_apply_lm_head_quant_method(lm_head, quant_method)
        ):
            want_fp32 = bool(
                getattr(self, "use_fp32_lm_head", False)
                or getattr(self, "use_fp32_lm_head_output", False)
            )
            tgv_logits = compute_lm_head_with_tgv(
                hidden_states, lm_head.weight, out, want_fp32=want_fp32
            )
            if tgv_logits is not None:
                _record_invocation("gemm_tgv")
                return tgv_logits
    return original(self, hidden_states, lm_head, embedding_bias, out=out)


# ---------------------------------------------------------------------------
# Slot 5: draft (dual-half SM103 EH RMSNorm + draft-extend row-select)
# ---------------------------------------------------------------------------
def _around_fused_eh_norm(
    original,
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float = 1e-6,
    *args,
    **kwargs,
) -> torch.Tensor:
    if (
        "draft" in _ACTIVE_SLOTS
        and not args
        and not kwargs
        and eh_norm_sm103_supported(
            inputs_embeds, previous_hidden, enorm_weight, hnorm_weight
        )
    ):
        _record_invocation("draft_eh_norm")
        return fused_eh_norm_sm103(
            inputs_embeds, previous_hidden, enorm_weight, hnorm_weight, eps
        )
    return original(
        inputs_embeds,
        previous_hidden,
        enorm_weight,
        hnorm_weight,
        eps,
        *args,
        **kwargs,
    )


def _around_stage_boundary_finish(
    original,
    self,
    hidden_states: Any,
    forward_batch: Any,
    *args,
    **kwargs,
):
    if "draft" in _ACTIVE_SLOTS and getattr(self, "_glm5_next_draft_rowselect", False):
        sel = compute_draft_extend_select_index(forward_batch)
        if sel is not None and sel.numel() > 0:
            did_prune = False
            if (
                isinstance(hidden_states, torch.Tensor)
                and sel.numel() < hidden_states.shape[0]
            ):
                hidden_states = hidden_states[sel]
                did_prune = True
            elif (
                hasattr(hidden_states, "partial")
                and isinstance(hidden_states.partial, torch.Tensor)
                and sel.numel() < hidden_states.partial.shape[0]
            ):
                hidden_states = dataclasses.replace(
                    hidden_states, partial=hidden_states.partial[sel]
                )
                did_prune = True
            if did_prune:
                rs = getattr(forward_batch, "residual_stream", None)
                if (
                    rs is not None
                    and rs.residual is not None
                    and rs.residual.shape[0] > sel.numel()
                ):
                    rs.residual = rs.residual[sel]
                _record_invocation("draft_rowselect")
    return original(self, hidden_states, forward_batch, *args, **kwargs)


def _around_get_pruned_states(
    original,
    self,
    hidden_states: torch.Tensor,
    hidden_states_before_norm: Optional[torch.Tensor],
    aux_hidden_states: Any,
    logits_metadata: Any,
):
    if "draft" in _ACTIVE_SLOTS:
        sel = getattr(logits_metadata, "draft_extend_select_index", None)
        if sel is not None and hidden_states.shape[0] == sel.shape[0]:
            meta = copy.copy(logits_metadata)
            meta.draft_extend_select_index = None
            return original(
                self,
                hidden_states,
                hidden_states_before_norm,
                aux_hidden_states,
                meta,
            )
    return original(
        self,
        hidden_states,
        hidden_states_before_norm,
        aux_hidden_states,
        logits_metadata,
    )


# ---------------------------------------------------------------------------
# Public installation entry points (called from BuiltGlm5Next / BuiltGlm5NextDraft)
# ---------------------------------------------------------------------------
def install_target_hooks(slots: frozenset[str]) -> None:
    """Register and apply HookRegistry hooks for active target slots."""
    target_slots = slots & {"moe_flash", "oneshot_ar_mhc", "kda_cluster", "gemm_tgv"}
    if not target_slots:
        return
    _ACTIVE_SLOTS.update(target_slots)

    if "moe_flash" in target_slots:
        _register_once(
            "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal_dual_stream",
            _around_moe_forward_dual_stream,
        )
        _register_once(
            "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal",
            _around_moe_forward_normal,
        )
    if "oneshot_ar_mhc" in target_slots:
        _register_once(
            "sglang.srt.models.glm5_next.Glm5NextDecoderLayer.forward",
            _around_glm5_next_decoder_layer_forward,
        )
    if "kda_cluster" in target_slots:
        _register_once(
            "sglang.srt.models.glm5_next.Glm5NextLinearAttention.forward",
            _around_glm5_next_linear_attn_forward,
        )
        _register_once(
            "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend._forward_target_verify",
            _around_kda_forward_target_verify,
        )
    if "gemm_tgv" in target_slots:
        _register_once(
            "sglang.kernels.ops.gemm.cutedsl_bf16_gemm.use_cutedsl_bf16_gemm",
            _around_use_cutedsl_bf16_gemm,
        )
        _register_once(
            "sglang.kernels.ops.gemm.cutedsl_bf16_gemm._pick_tactic",
            _around_pick_tactic,
        )
        _register_once(
            "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
            _around_compute_lm_head,
        )
    _apply_registered_hooks()


def extract_mhc_state(layer: Any) -> Optional[Any]:
    """Return the MHCState attached to a Glm5NextDecoderLayer's attn_boundary, or None."""
    attn_boundary = getattr(layer, "attn_boundary", None)
    plan = getattr(attn_boundary, "plan", None)
    edges = getattr(plan, "edges", None)
    if not edges:
        return None
    edge = next(iter(edges.values()))
    read = getattr(getattr(getattr(edge, "incoming", None), "need", None), "read", None)
    return getattr(read, "state", None)


def install_draft_hooks() -> None:
    """Register and apply HookRegistry hooks for the pure-BF16 NextN draft slot."""
    _ACTIVE_SLOTS.add("draft")
    _register_once(
        "sglang.kernels.ops.layernorm.fused_eh_norm.fused_eh_norm",
        _around_fused_eh_norm,
    )
    _register_once(
        "sglang.srt.layers.layer_boundary.stage.StageBoundary.finish",
        _around_stage_boundary_finish,
    )
    _register_once(
        "sglang.srt.layers.logits_processor.LogitsProcessor._get_pruned_states",
        _around_get_pruned_states,
    )
    _apply_registered_hooks()
