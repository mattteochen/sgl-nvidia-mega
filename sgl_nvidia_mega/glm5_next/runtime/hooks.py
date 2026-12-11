# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Live HookRegistry wiring for GLM-5.3-Flash SM103 slots.

Hooks are registered only when ``BuiltGlm5Next.build`` or
``BuiltGlm5NextDraft._build`` runs under ``--enable-nvidia-megakernel``.
Nothing is registered at plugin import or ``plugin.register()`` time.
All per-layer megakernel state lives in module registries keyed by ``id(...)``
so SGLang module instances are never mutated with private attributes.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from typing import Any, Optional

import torch
import torch.nn.functional as F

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
    get_mega_moe_flash_runtime,
    get_routing_bias,
    mega_nvfp4_moe_handback_reason,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/ops/gemm/cutedsl_bf16_gemm.py": (
        "_pick_tactic",
        "use_cutedsl_bf16_gemm",
    ),
    "kernels/ops/layernorm/fused_eh_norm.py": ("fused_eh_norm",),
    "srt/arg_groups/fields/exec_.py": (
        "enable_linear_replayssm_spec",
        "enable_quant_communications",
    ),
    "srt/batch_invariant_ops/__init__.py": ("is_batch_invariant_mode_enabled",),
    "srt/distributed/communication_op.py": ("tensor_model_parallel_all_reduce",),
    "srt/layers/attention/hybrid_linear_attn_backend.py": (
        "MambaAttnBackendBase",
        "state_layer_cache",
        "state_pool",
        "req_to_token_pool",
    ),
    "srt/layers/attention/linear/kda_backend.py": (
        "KDAAttnBackend",
        "_forward_target_verify",
        "forward_metadata",
        "verify_intermediate_state_indices",
        "retrieve_parent_token",
        "query_start_loc",
    ),
    "srt/layers/attention/linear/utils.py": (
        "select_verify_intermediate_state_indices",
    ),
    "srt/layers/attention/mamba/mamba2_metadata.py": (
        "mamba_cache_indices",
        "request_units",
        "verify_scratch_rows",
    ),
    "srt/mem_cache/memory_pool.py": ("replayssm_request_ring",),
    "srt/layers/cp/interleave.py": (
        "cp_interleave_to_sequence_order",
        "cp_sequence_to_interleave_order",
    ),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/output.py": ("DeferredFinalize",),
    "srt/layers/layer_boundary/prepare.py": ("AttentionInputs",),
    "srt/layers/layer_boundary/residual/batch.py": ("stream_of",),
    "srt/layers/layer_boundary/residual/mhc.py": (
        "MHCState",
        "apply_post",
        "clear_coefficients",
        "h_res",
        "h_post",
    ),
    "srt/layers/layer_boundary/stage.py": (
        "StageBoundary",
        "finish",
        "prepare",
        "plan",
        "input_on_attn_tp_slices",
        "uses_row_transport",
    ),
    "srt/layers/logits_processor.py": (
        "LogitsProcessor",
        "_compute_lm_head",
        "_get_pruned_states",
        "should_apply_lm_head_quant_method",
        "rl_on_policy_target",
        "use_fp32_lm_head",
        "use_fp32_lm_head_output",
        "draft_extend_select_index",
    ),
    "srt/layers/moe/topk.py": (
        "TopKOutputFormat",
        "BYPASSED",
        "STANDARD",
        "topk_config",
        "apply_routed_scaling_factor_on_output",
        "forward_cuda",
        "topk_ids",
        "topk_weights",
        "router_logits",
        "format",
    ),
    "srt/model_executor/forward_batch_info.py": (
        "forward_mode",
        "ragged_verify_layout",
        "spec_info",
        "batch_size",
        "req_pool_indices",
        "residual_stream",
    ),
    "srt/model_executor/forward_mode.py": ("is_idle", "is_target_verify"),
    "srt/models/deepseek_v2.py": (
        "DeepseekV2MoE",
        "forward_normal",
        "forward_normal_dual_stream",
        "gate",
        "topk",
        "experts",
        "shared_experts",
        "num_fused_shared_experts",
        "routed_scaling_factor",
        "reduce_results",
        "alt_stream",
        "_forward_shared_experts",
        "_shared_expert_tp1",
        "_adds_replicated_output",
        "is_hash",
    ),
    "srt/models/glm5_next.py": (
        "Glm5NextDecoderLayer",
        "Glm5NextLinearAttention",
        "forward",
        "_run_attn",
        "attn_boundary",
        "ffn_boundary",
        "hc_attn_fn",
        "hc_attn_scale",
        "hc_attn_base",
        "hc_ffn_fn",
        "hc_ffn_scale",
        "hc_ffn_base",
        "input_layernorm",
        "post_attention_layernorm",
        "mlp",
        "self_attn",
        "is_linear_attn",
        "attn",
        "o_norm",
        "o_proj",
        "head_dim",
        "fused_fg_b_proj",
        "do_fuse_qkvbfg",
        "fused_qkvbfg_a_proj",
        "split_sizes",
        "qkv_proj",
        "fused_bfg_a_proj",
        "bfg_split_sizes",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
    "srt/runtime_context.py": (
        "get_exec",
        "get_forward",
        "scoped",
        '"sp_active"',
        '"defer_moe_finalize"',
        '"flashinfer_trtllm_bypass"',
    ),
}

logger = logging.getLogger(__name__)

_INSTALLED_TARGETS: set[str] = set()
_ACTIVE_SLOTS: set[str] = set()
_INVOCATION_COUNTS: dict[str, int] = {}
_LOGGED_FIRST_USE: set[str] = set()
_LOGGED_HANDBACKS: set[tuple[str, str]] = set()
_DEFERRED_FFN: Optional[tuple[int, Any, Any]] = None

# Per-layer megakernel registries (stored here instead of mutating SGLang modules).
_MOE_FLASH_MODULES: set[int] = set()
_MHC_LAYER_STATES: dict[int, Any] = {}
_KDA_ROUTERS: dict[int, Any] = {}
_KDA_CLUSTER_INPUTS: dict[int, tuple[Any, torch.Tensor, torch.Tensor]] = {}
_KDA_CLUSTER_CONSUMED: set[int] = set()
_DRAFT_ROWSELECT_BOUNDARIES: set[int] = set()
_GEMM_PLAN: Optional[Any] = None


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


def _log_handback_once(slot: str, reason: str) -> None:
    key = (slot, reason.split("(", 1)[0])
    if key in _LOGGED_HANDBACKS:
        return
    _LOGGED_HANDBACKS.add(key)
    if _is_rank0():
        logger.info(
            "NVIDIA megakernel: GLM-5.3-Flash slot %s handing back to SGLang: %s",
            slot,
            reason,
        )


def register_moe_flash_module(mlp: Any) -> None:
    _MOE_FLASH_MODULES.add(id(mlp))


def register_mhc_layer(layer: Any, mhc_state: Any) -> None:
    _MHC_LAYER_STATES[id(layer)] = mhc_state


def register_kda_router(linear_attn_module: Any, router: Any) -> None:
    _KDA_ROUTERS[id(linear_attn_module)] = router


def register_draft_rowselect_boundary(attn_boundary: Any) -> None:
    _DRAFT_ROWSELECT_BOUNDARIES.add(id(attn_boundary))


def set_gemm_plan(plan: Optional[Any]) -> None:
    global _GEMM_PLAN
    _GEMM_PLAN = plan


def slot_invocation_counts() -> dict[str, int]:
    """Return per-slot live invocation counts since build()."""
    return dict(_INVOCATION_COUNTS)


def reset_runtime_state() -> None:
    """Reset runtime hook bookkeeping (intended for unit tests)."""
    global _DEFERRED_FFN, _GEMM_PLAN
    _INSTALLED_TARGETS.clear()
    _ACTIVE_SLOTS.clear()
    _INVOCATION_COUNTS.clear()
    _LOGGED_FIRST_USE.clear()
    _LOGGED_HANDBACKS.clear()
    _MOE_FLASH_MODULES.clear()
    _MHC_LAYER_STATES.clear()
    _KDA_ROUTERS.clear()
    _KDA_CLUSTER_INPUTS.clear()
    _KDA_CLUSTER_CONSUMED.clear()
    _DRAFT_ROWSELECT_BOUNDARIES.clear()
    _DEFERRED_FFN = None
    _GEMM_PLAN = None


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
    if topk_output.format == TopKOutputFormat.STANDARD:
        topk = getattr(moe_module, "topk", None)
        tc = getattr(topk, "topk_config", None) if topk is not None else None
        fused_in_topk = bool(
            getattr(tc, "apply_routed_scaling_factor_on_output", False)
        )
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
    raise RuntimeError(
        f"Nvfp4MoeSmallM_Flash received unexpected topk_output.format={topk_output.format!r}"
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


def _moe_call_handback_reason(
    moe_module: Any,
    hidden_states: torch.Tensor,
    kwargs: dict[str, Any],
    *,
    force_bypass: bool,
) -> Optional[str]:
    if getattr(moe_module, "is_hash", False):
        return "hash_moe"
    if kwargs.get("num_token_non_padded") is not None:
        return "num_token_non_padded"
    if kwargs.get("use_vision_topk", False):
        return "use_vision_topk"
    if kwargs.get("return_moe_output", False):
        return "return_moe_output"
    if kwargs.get("leave_output_sum", False):
        return "leave_output_sum"
    return mega_nvfp4_moe_handback_reason(
        moe_module, hidden_states, force_bypass=force_bypass
    )


def _around_moe_forward_dual_stream(
    original,
    self,
    hidden_states: torch.Tensor,
    gemm_output_zero_allocator: Any = None,
    *args,
    **kwargs,
):
    if "moe_flash" not in _ACTIVE_SLOTS or id(self) not in _MOE_FLASH_MODULES:
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    from sglang.srt.runtime_context import get_forward

    bypass = bool(get_forward().flashinfer_trtllm_bypass)
    reason = _moe_call_handback_reason(self, hidden_states, kwargs, force_bypass=bypass)
    if reason is not None:
        _log_handback_once("moe_flash", reason)
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    router_logits = self.gate(hidden_states, gemm_output_zero_allocator)
    if bypass:
        topk_output = self.topk.forward_cuda(hidden_states, router_logits)
    else:
        topk_output = self.topk(hidden_states, router_logits)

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
    if "moe_flash" not in _ACTIVE_SLOTS or id(self) not in _MOE_FLASH_MODULES:
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    reason = _moe_call_handback_reason(self, hidden_states, kwargs, force_bypass=False)
    if reason is not None:
        _log_handback_once("moe_flash", reason)
        return original(
            self, hidden_states, gemm_output_zero_allocator, *args, **kwargs
        )

    router_logits = self.gate(hidden_states, gemm_output_zero_allocator)
    topk_output = self.topk(hidden_states, router_logits)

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


def _decoder_layer_handback_reason(
    layer: Any,
    rt: Any,
    hidden_states: torch.Tensor,
    forward_batch: Any,
    deferred: Optional[tuple[Any, Any]],
    capture_output: Any,
) -> Optional[str]:
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.runtime_context import get_exec, get_forward

    if rt is None:
        return "runtime_unavailable"
    if capture_output is not None:
        return "capture_output"
    if get_forward().sp_active:
        return "sp_active"
    if get_attn_tp_context().input_scattered:
        return "input_scattered"
    if is_batch_invariant_mode_enabled():
        return "batch_invariant_mode"
    if get_exec().comm.enable_quant_communications:
        return "quant_communications"
    uses_rt = getattr(layer.ffn_boundary, "uses_row_transport", None)
    if uses_rt is not None and uses_rt(forward_batch):
        return "uses_row_transport"
    m = (
        _owed_num_tokens(deferred[1], hidden_states)
        if deferred is not None
        else int(hidden_states.shape[0])
    )
    if not rt.supports_m(m):
        return f"m_out_of_range(m={m},max_m={rt.max_m})"
    return None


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
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.layers.layer_boundary.prepare import AttentionInputs
    from sglang.srt.layers.layer_boundary.residual.batch import stream_of
    from sglang.srt.runtime_context import get_forward

    stream = stream_of(forward_batch)
    deferred = _pop_deferred_ffn(stream)

    my_mhc_state = _MHC_LAYER_STATES.get(id(self))
    if "oneshot_ar_mhc" not in _ACTIVE_SLOTS or my_mhc_state is None:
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

    rt = get_oneshot_ar_mhc_runtime()
    reason = _decoder_layer_handback_reason(
        self, rt, hidden_states, forward_batch, deferred, capture_output
    )
    if reason is not None:
        _log_handback_once("oneshot_ar_mhc", reason)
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
def _linear_attn_handback_reason(
    module: Any, router: Any, hidden_states: torch.Tensor, forward_batch: Any
) -> Optional[str]:
    if forward_batch.forward_mode.is_idle():
        return "forward_mode=idle"
    if not forward_batch.forward_mode.is_target_verify():
        return "forward_mode!=target_verify"
    if getattr(forward_batch, "ragged_verify_layout", None) is not None:
        return "ragged_verify_layout"
    if getattr(forward_batch, "spec_info", None) is None:
        return "missing_spec_info"
    if not hasattr(module, "fused_fg_b_proj"):
        return "missing_fused_fg_b_proj"

    from sglang.srt.runtime_context import get_exec

    if not bool(get_exec().mamba.enable_linear_replayssm_spec):
        return "replayssm_disabled"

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
        return f"cluster_unsupported(requests={b_req},queries={q_w})"
    return None


def _around_glm5_next_linear_attn_forward(
    original,
    self,
    hidden_states: torch.Tensor,
    forward_batch: Any,
    **kwargs,
):
    router = _KDA_ROUTERS.get(id(self))
    if "kda_cluster" not in _ACTIVE_SLOTS or router is None:
        return original(self, hidden_states, forward_batch, **kwargs)

    reason = _linear_attn_handback_reason(self, router, hidden_states, forward_batch)
    if reason is not None:
        _log_handback_once("kda_cluster", reason)
        return original(self, hidden_states, forward_batch, **kwargs)

    from sglang.srt.layers.cp.interleave import (
        cp_interleave_to_sequence_order,
        cp_sequence_to_interleave_order,
    )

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

    attn_key = id(self.attn)
    _KDA_CLUSTER_INPUTS[attn_key] = (router, f_a, g_a)
    _KDA_CLUSTER_CONSUMED.discard(attn_key)
    try:
        core_attn_out = self.attn(
            forward_batch,
            mixed_qkv=mixed_qkv,
            a=f_a.unsqueeze(0),
            b=beta.unsqueeze(0),
        )
    finally:
        _KDA_CLUSTER_INPUTS.pop(attn_key, None)

    consumed = attn_key in _KDA_CLUSTER_CONSUMED
    _KDA_CLUSTER_CONSUMED.discard(attn_key)
    if not consumed:
        g_proj_states = F.linear(g_a, router.g_b_weight)
        norm_gate = g_proj_states.unflatten(-1, (-1, self.head_dim))
        core_attn_out = self.o_norm(core_attn_out, norm_gate)
    core_attn_out = core_attn_out.squeeze(0).flatten(-2)
    return cp_sequence_to_interleave_order(
        self.o_proj(core_attn_out)[0], forward_batch, gathered_rows
    )


def _kda_verify_handback_reason(
    backend: Any,
    mamba_cache_params: Any,
    forward_batch: Any,
    seq_len: int,
) -> Optional[str]:
    if getattr(mamba_cache_params, "replayssm_rawv", None) is None:
        return "missing_replayssm_rawv"
    if getattr(forward_batch, "ragged_verify_layout", None) is not None:
        return "ragged_verify_layout"
    if (
        backend.state_pool is not None
        and backend.state_pool.replayssm_request_ring
        and backend.forward_metadata.request_units is None
    ):
        return "missing_replayssm_ring_indices"
    if backend.forward_metadata.retrieve_parent_token is not None:
        return "retrieve_parent_token"
    draft_token_num = int(forward_batch.spec_info.draft_token_num)
    if draft_token_num <= 0 or seq_len % draft_token_num != 0:
        return (
            f"invalid_verify_shape(seq_len={seq_len},draft_token_num={draft_token_num})"
        )
    return None


def _around_kda_forward_target_verify(
    original,
    self,
    layer: Any,
    forward_batch: Any,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
):
    attn_key = id(layer)
    k3_in = _KDA_CLUSTER_INPUTS.get(attn_key)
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
    reason = _kda_verify_handback_reason(
        self, mamba_cache_params, forward_batch, seq_len
    )
    if reason is not None:
        _log_handback_once("kda_cluster", reason)
        a_full = F.linear(f_a[:seq_len], router.f_b_weight).unsqueeze(0)
        return original(self, layer, forward_batch, mixed_qkv, a_full, b)

    draft_token_num = int(forward_batch.spec_info.draft_token_num)
    num_req = seq_len // draft_token_num
    cache_indices = fm.mamba_cache_indices
    query_start_loc = fm.query_start_loc
    ring_indices = (
        fm.request_units[:num_req]
        if self.state_pool is not None and self.state_pool.replayssm_request_ring
        else None
    )
    intermediate_state_indices = select_verify_intermediate_state_indices(
        self.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: cache_indices[: query_start_loc.shape[0] - 1] >= 0,
        self.req_to_token_pool.size,
        fm.verify_scratch_rows,
    )
    conv_states = mamba_cache_params.conv[0]
    ssm_states = mamba_cache_params.temporal
    rings = (
        mamba_cache_params.replayssm_rawv,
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
        ring_indices=ring_indices,
    )
    _KDA_CLUSTER_CONSUMED.add(attn_key)
    _record_invocation("kda_cluster")
    return out_2d.view(1, seq_len, layer.num_v_heads, layer.head_v_dim)


# ---------------------------------------------------------------------------
# Slot 4: gemm_tgv (calibrated SM103 BF16 TGV / cuBLAS dispatch, M <= 64)
# ---------------------------------------------------------------------------
def _around_use_cutedsl_bf16_gemm(original, m: int, n: int, k: int) -> bool:
    if "gemm_tgv" in _ACTIVE_SLOTS and _GEMM_PLAN is not None:
        dec = _GEMM_PLAN.tgv_decision(m, n, k)
        if dec is not None:
            if dec:
                _record_invocation("gemm_tgv")
            return dec
    return original(m, n, k)


def _around_pick_tactic(original, m: int, n: int, k: int) -> int:
    if "gemm_tgv" in _ACTIVE_SLOTS and _GEMM_PLAN is not None:
        tactic = _GEMM_PLAN.tgv_tactic(m, n, k)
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
        and _GEMM_PLAN is not None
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
                hidden_states,
                lm_head.weight,
                out,
                want_fp32=want_fp32,
                plan=_GEMM_PLAN,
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
    if "draft" in _ACTIVE_SLOTS and id(self) in _DRAFT_ROWSELECT_BOUNDARIES:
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
