# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Built GLM-5.3-Flash (``Glm5NextForConditionalGeneration``) SM103 megakernel runtime."""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Optional

import torch
from sglang.kernels.plugin_kernels.nvidia.spec import Step

from sgl_nvidia_mega.glm5_next import SWIGLU_LIMIT
from sgl_nvidia_mega.glm5_next.runtime import hooks
from sgl_nvidia_mega.glm5_next.sm103 import gemm_plan as sm103_gemm_plan
from sgl_nvidia_mega.glm5_next.sm103.kda.kda_cluster_integration import (
    attach_to_glm5_next_layer,
)
from sgl_nvidia_mega.glm5_next.sm103.mhc.api import (
    ONESHOT_AR_MHC_MAX_M,
    prepare_oneshot_ar_mhc_runtime,
)
from sgl_nvidia_mega.glm5_next.sm103.moe.constants import MOE_FLASH_MAX_M
from sgl_nvidia_mega.glm5_next.sm103.moe.mega_moe_flash_runtime import (
    prepare_nvfp4_moe_layer,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py": ("BuildContext", "deadline_s", "Step"),
}

logger = logging.getLogger(__name__)

SLOTS_ENV = "SGLANG_NVIDIA_MEGAKERNEL_SLOTS"
ALL_SLOTS: frozenset[str] = frozenset(
    {"moe_flash", "oneshot_ar_mhc", "kda_cluster", "gemm_tgv", "draft"}
)
EAGER_TEST_SWITCHES = ("SGLANG_NVIDIA_MEGAKERNEL_PARITY",)


def active_slots() -> frozenset[str]:
    """Return the active slot set, respecting ``SGLANG_NVIDIA_MEGAKERNEL_SLOTS``."""
    raw = os.environ.get(SLOTS_ENV)
    if raw is None:
        return ALL_SLOTS
    stripped = raw.strip()
    if not stripped:
        return frozenset()
    return frozenset(s.strip() for s in stripped.split(",") if s.strip())


def slot_reasons() -> list[str]:
    """Return refusal reasons for unknown slot names in ``SGLANG_NVIDIA_MEGAKERNEL_SLOTS``."""
    unknown = sorted(active_slots() - ALL_SLOTS)
    if unknown:
        return [
            f"{SLOTS_ENV} lists unknown glm5_next slot(s): {', '.join(unknown)} "
            f"(known: {', '.join(sorted(ALL_SLOTS))})"
        ]
    return []


def eager_steps_allowed() -> bool:
    return any(os.environ.get(k, "") not in ("", "0") for k in EAGER_TEST_SWITCHES)


def select_gemm_plan(
    device_capability: Optional[tuple[int, int]] = None,
) -> Optional[Any]:
    """Select the architecture-specific BF16 GEMM plan for ``device_capability``."""
    if device_capability is None:
        if not torch.cuda.is_available():
            return None
        device_capability = torch.cuda.get_device_capability()
    if device_capability == (10, 3):
        return sm103_gemm_plan
    return None


def model_disable_reasons(model: Any) -> list[str]:
    """Verify loaded GLM-5.3-Flash target model invariants (pure-BF16 LM head, swiglu_limit=10.0)."""
    reasons: list[str] = []
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        lm_w = getattr(lm_head, "weight", None)
        if isinstance(lm_w, torch.Tensor) and lm_w.dtype != torch.bfloat16:
            reasons.append(
                f"lm_head.weight dtype {lm_w.dtype} != torch.bfloat16 "
                "(pure-BF16 LM head required)"
            )
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return reasons
    for idx, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        experts = getattr(mlp, "experts", None)
        if experts is None:
            continue
        rc = getattr(experts, "moe_runner_config", None)
        if rc is None:
            reasons.append(f"layer {idx} MoE missing moe_runner_config")
            continue
        raw_lim = getattr(rc, "gemm1_clamp_limit", None)
        if raw_lim is None:
            raw_lim = getattr(rc, "swiglu_limit", None)
        if raw_lim is None or abs(float(raw_lim) - SWIGLU_LIMIT) > 1e-6:
            reasons.append(
                f"layer {idx} MoE swiglu_limit {raw_lim!r} != required {SWIGLU_LIMIT!r}"
            )
    return reasons


class BuiltGlm5Next:
    """Built GLM-5.3-Flash SM103 megakernel handle registered with SGLang."""

    draft_sampler: Optional[Callable] = None
    draft_loop: Optional[Callable] = None
    draft_extend: Optional[Callable] = None
    begin_draft_round: Optional[Callable] = None
    graph_variants = None
    speculative_runtime_hooks = None

    def __init__(
        self,
        *,
        slots: frozenset[str],
        prepared_layers: Optional[dict[str, int]] = None,
    ) -> None:
        self.widths: tuple[int, ...] = ()
        self.slots = frozenset(slots)
        self.prepared_layers: dict[str, int] = dict(prepared_layers or {})

    def summary(self) -> str:
        if not self.slots:
            return "GLM-5.3-Flash SM103: SGLang forward (no slot active)"
        parts = [f"slots={sorted(self.slots)}"]
        if self.prepared_layers:
            parts.append(
                "prepared="
                + ",".join(f"{k}:{v}" for k, v in sorted(self.prepared_layers.items()))
            )
        return f"GLM-5.3-Flash SM103: {', '.join(parts)}"

    def plan(
        self,
        input_ids: Any,
        forward_batch: Any,
        input_embeds: Any = None,
        pp_proxy_tensors: Any = None,
    ) -> Optional[Step]:
        return None

    def forward(
        self,
        step: Step,
        original: Callable,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # Target slots execute live through the prepared SM103 layer runtimes and
        # HookRegistry around-hooks installed in build().
        return original(*args, **kwargs)


def _is_rank0() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def _prepare_target_model(
    model: Any, slots: frozenset[str], *, deadline_s: float
) -> dict[str, int]:
    """Prepare every active target slot on ``model`` and install its live hooks."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return {}

    prepared: dict[str, int] = {}
    live_slots: set[str] = set()

    if "moe_flash" in slots:
        moe_count = 0
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            experts = getattr(mlp, "experts", None)
            if experts is None:
                continue
            prepare_nvfp4_moe_layer(experts, getattr(experts, "quant_method", None))
            hooks.register_moe_flash_module(mlp)
            moe_count += 1
        if moe_count > 0:
            prepared["moe_flash"] = moe_count
            live_slots.add("moe_flash")

    if "oneshot_ar_mhc" in slots:
        rt = prepare_oneshot_ar_mhc_runtime(deadline_s=deadline_s)
        if rt is not None:
            mhc_count = 0
            for layer in layers:
                if not hasattr(layer, "hc_attn_fn") or not hasattr(layer, "hc_ffn_fn"):
                    continue
                mhc_state = hooks.extract_mhc_state(layer)
                if mhc_state is None:
                    continue
                hooks.register_mhc_layer(layer, mhc_state)
                mhc_count += 1
            if mhc_count > 0:
                prepared["oneshot_ar_mhc"] = mhc_count
                live_slots.add("oneshot_ar_mhc")

    if "kda_cluster" in slots:
        kda_count = 0
        for layer in layers:
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is None or not getattr(layer, "is_linear_attn", False):
                continue
            router = attach_to_glm5_next_layer(self_attn)
            if router is not None:
                hooks.register_kda_router(self_attn, router)
                kda_count += 1
        if kda_count > 0:
            prepared["kda_cluster"] = kda_count
            live_slots.add("kda_cluster")

    if "gemm_tgv" in slots:
        plan = select_gemm_plan()
        if plan is not None:
            hooks.set_gemm_plan(plan)
            prepared["gemm_tgv"] = 1
            live_slots.add("gemm_tgv")

    if live_slots:
        hooks.install_target_hooks(frozenset(live_slots))
        if _is_rank0():
            logger.info(
                "NVIDIA megakernel: GLM-5.3-Flash target active: slots=%s "
                "(moe_flash=%d layers M<=%d, oneshot_ar_mhc=%d layers M<=%d, "
                "kda_cluster=%d layers, gemm_tgv=%s)",
                sorted(live_slots),
                prepared.get("moe_flash", 0),
                MOE_FLASH_MAX_M,
                prepared.get("oneshot_ar_mhc", 0),
                ONESHOT_AR_MHC_MAX_M,
                prepared.get("kda_cluster", 0),
                "on" if "gemm_tgv" in live_slots else "off",
            )
    return prepared


def build(model: Any, ctx: Any) -> BuiltGlm5Next:
    """Prepare the GLM-5.3-Flash SM103 megakernel state and install live hooks."""
    slots = active_slots()
    prepared = (
        _prepare_target_model(model, slots, deadline_s=ctx.deadline_s) if slots else {}
    )
    return BuiltGlm5Next(slots=slots, prepared_layers=prepared)
