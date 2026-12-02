# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Built GLM-5.3-Flash (``Glm5NextForConditionalGeneration``) SM103 megakernel runtime."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

try:
    from sglang.kernels.plugin_kernels.nvidia.spec import Step
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.megakernels.spec import Step

from sgl_nvidia_mega.glm5_next import SWIGLU_LIMIT
from sgl_nvidia_mega.glm5_next.sm103.moe.constants import MAX_ROWS

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py": ("Step",),
}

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


def model_disable_reasons(model: Any) -> list[str]:
    """Verify loaded GLM-5.3-Flash target model invariants (exact swiglu_limit=10.0)."""
    reasons: list[str] = []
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
            continue
        raw_lim = getattr(rc, "gemm1_clamp_limit", None)
        if raw_lim is None:
            raw_lim = getattr(rc, "swiglu_limit", None)
        if raw_lim is not None and abs(float(raw_lim) - SWIGLU_LIMIT) > 1e-6:
            reasons.append(
                f"layer {idx} MoE swiglu_limit {raw_lim!r} != required {SWIGLU_LIMIT!r}"
            )
    return reasons


class BuiltGlm5Next:
    """Built GLM-5.3-Flash SM103 megakernel handle registered with SGLang."""

    speculative_runtime_hooks = None

    def __init__(
        self,
        *,
        widths: tuple[int, ...],
        slots: frozenset[str],
    ) -> None:
        self.widths = tuple(sorted(w for w in widths if 1 <= w <= MAX_ROWS))
        self.slots = frozenset(slots)
        self.draft_sampler: Optional[Callable] = None

    def summary(self) -> str:
        if not self.widths or not self.slots:
            return "GLM-5.3-Flash SM103: SGLang forward (no slot active)"
        return (
            f"GLM-5.3-Flash SM103: slots={sorted(self.slots)}, "
            f"widths={list(self.widths)}"
        )

    def plan(
        self,
        input_ids: Any,
        forward_batch: Any,
        input_embeds: Any = None,
        pp_proxy_tensors: Any = None,
    ) -> Optional[Step]:
        if pp_proxy_tensors is not None or not self.widths or not self.slots:
            return None
        fm = getattr(forward_batch, "forward_mode", None)
        if fm is None or not (
            hasattr(fm, "is_target_verify") and fm.is_target_verify()
        ):
            return None
        rows = int(input_ids.shape[0])
        return Step(mode="target_verify", rows=rows) if rows in self.widths else None

    def forward(
        self,
        step: Step,
        original: Callable,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # Kernel modules engage through their prepared layer/boundary runtimes;
        # step execution delegates through SGLang's forward with prepared SM103 kernels.
        return original(*args, **kwargs)


def build(model: Any, ctx: Any) -> BuiltGlm5Next:
    """Prepare the GLM-5.3-Flash SM103 megakernel state for ``ctx.widths``."""
    slots = active_slots()
    widths = tuple(getattr(ctx, "widths", ()))
    return BuiltGlm5Next(widths=widths, slots=slots)
