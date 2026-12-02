# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3-Flash NextN draft (``Glm5NextForConditionalGenerationNextN``) spec for GB300 SM103.

Preserves pure-BF16 draft weights, activations, and LM head: any quantized draft weight
or draft quantization environment switch causes the spec to refuse at startup/load.
All draft optimizations are exact or structural (dual-half SM103 EH RMSNorm, bit-exact
draft-extend row-select, TP2/TP4 row-parallel BF16 ``eh_proj``, and calibrated H=4096
BF16 TGV ``lm_head`` dispatch).
"""

from __future__ import annotations

from typing import Any, Callable, Optional

try:
    from sglang.kernels.plugin_kernels.nvidia.spec import (
        Feature,
        MegakernelSpec,
        Numerics,
        NumericsKind,
        Requirements,
        Step,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.megakernels.spec import (
        Feature,
        MegakernelSpec,
        Numerics,
        NumericsKind,
        Requirements,
        Step,
    )

from sgl_nvidia_mega.glm5_next import DRAFT_ARCHITECTURE, MODEL_TYPE
from sgl_nvidia_mega.glm5_next import spec as target
from sgl_nvidia_mega.glm5_next.runtime import active_slots

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py": (
        "Feature",
        "SPECULATIVE_DECODING",
        "MULTI_NODE_TP",
        "MegakernelSpec",
        "Numerics",
        "NumericsKind",
        "TOLERANCE",
        "Requirements",
        "config_disable_reasons",
        "model_disable_reasons",
        "Step",
    ),
    "srt/environ.py": (
        "envs",
        "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
        "SGLANG_GLM_NEXTN_MOE_PTPC",
    ),
}

ARCHITECTURE = DRAFT_ARCHITECTURE

# HF config fields the NextN draft kernels depend on.
DRAFT_HF_FIELDS = (
    "hidden_size",
    "num_attention_heads",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "swiglu_limit",
)

TOLERANCES = {
    # Dual-half SM103 EH RMSNorm vs FP32 reference
    "draft.eh_norm.ulp": 1,
    # Bit-exact draft-extend row-select
    "draft.rowselect.select.max_abs": 0.0,
    # TP2/TP4 row-parallel BF16 eh_proj vs replicated BF16 eh_proj
    "draft.eh_proj.err_ratio": 1.1,
}

NUMERICS = Numerics(kind=NumericsKind.TOLERANCE, tolerances=TOLERANCES)


class BuiltGlm5NextDraft:
    """Built GLM-5.3-Flash NextN draft handle registered with SGLang."""

    widths: tuple[int, ...] = ()
    draft_sampler = None
    draft_loop = None
    draft_extend = None
    begin_draft_round = None
    graph_variants = None
    speculative_runtime_hooks = None

    def __init__(self, *, widths: tuple[int, ...] = (), active: bool = False) -> None:
        self.widths = tuple(sorted(widths)) if active else ()
        self.active = bool(active)

    def summary(self) -> str:
        if not self.active:
            return "GLM-5.3-Flash NextN draft: SGLang forward (slot draft off)"
        return (
            "GLM-5.3-Flash NextN draft: pure-BF16 SM103 helpers "
            f"(widths={list(self.widths)})"
        )

    def plan(
        self,
        input_ids: Any,
        forward_batch: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[Step]:
        return None

    def forward(
        self,
        step: Step,
        original: Callable,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        return original(*args, **kwargs)


def _draft_quant_env_reasons() -> list[str]:
    """Refuse if any NextN draft quantization environment flag is enabled."""
    from sglang.srt.environ import envs

    reasons: list[str] = []
    for env_name in ("SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE", "SGLANG_GLM_NEXTN_MOE_PTPC"):
        env_var = getattr(envs, env_name, None)
        if env_var is not None and env_var.get():
            reasons.append(
                f"{env_name} must be 0: NextN draft requires pure-BF16 weights, "
                "activations, and LM head"
            )
    return reasons


def _bf16_weight_reasons(model: Any) -> list[str]:
    """Verify loaded NextN draft weights (eh_proj, lm_head, MLP/MoE) are pure BF16."""
    import torch

    reasons: list[str] = []
    inner = getattr(model, "model", model)

    def _check_tensor(label: str, tensor: Any) -> None:
        if isinstance(tensor, torch.Tensor) and tensor.dtype != torch.bfloat16:
            reasons.append(
                f"NextN draft {label} dtype {tensor.dtype} != torch.bfloat16 "
                "(pure-BF16 draft required)"
            )

    eh_proj = getattr(inner, "eh_proj", None)
    if eh_proj is not None:
        _check_tensor("eh_proj.weight", getattr(eh_proj, "weight", None))

    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        _check_tensor("lm_head.weight", getattr(lm_head, "weight", None))

    layers = getattr(inner, "layers", None)
    if layers is None:
        single_layer = getattr(inner, "decoder", None)
        layers = [single_layer] if single_layer is not None else []

    for idx, layer in enumerate(layers):
        if layer is None:
            continue
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        experts = getattr(mlp, "experts", None)
        if experts is not None:
            for attr in ("w13_weight", "w2_weight"):
                _check_tensor(
                    f"layer[{idx}].experts.{attr}", getattr(experts, attr, None)
                )
            for scale_attr in ("w13_weight_scale", "w2_weight_scale"):
                if getattr(experts, scale_attr, None) is not None:
                    reasons.append(
                        f"NextN draft layer[{idx}].experts.{scale_attr} is present "
                        "(quantized draft MoE is disallowed; pure-BF16 draft required)"
                    )
        for proj_name in ("gate_up_proj", "down_proj"):
            proj = getattr(mlp, proj_name, None)
            if proj is not None:
                _check_tensor(
                    f"layer[{idx}].mlp.{proj_name}.weight",
                    getattr(proj, "weight", None),
                )
    return reasons


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    return _draft_quant_env_reasons() + target.text_config_reasons(
        hf_config, fields=DRAFT_HF_FIELDS
    )


def _model_disable_reasons(model, hf_config) -> list[str]:
    return _draft_quant_env_reasons() + _bf16_weight_reasons(model)


def _build(model, hf_config, ctx) -> BuiltGlm5NextDraft:
    draft_on = "draft" in active_slots()
    widths = tuple(getattr(ctx, "widths", ()))
    return BuiltGlm5NextDraft(widths=widths, active=draft_on)


SPEC = MegakernelSpec(
    name="GLM-5.3-Flash NextN draft",
    requires=Requirements(
        isas=target.SPEC.requires.isas,
        tp_sizes=target.SPEC.requires.tp_sizes,
        dtypes=target.SPEC.requires.dtypes,
        decode_graph_backends=target.SPEC.requires.decode_graph_backends,
        hf_config={"model_type": MODEL_TYPE},
        env=target.SPEC.requires.env,
    ),
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.MULTI_NODE_TP}),
    numerics=NUMERICS,
    max_rows=target.SPEC.max_rows,
    build=_build,
    api_version=target.API_VERSION,
    model_disable_reasons=_model_disable_reasons,
    config_disable_reasons=_config_disable_reasons,
)

__all__ = [
    "ARCHITECTURE",
    "BuiltGlm5NextDraft",
    "DRAFT_HF_FIELDS",
    "NUMERICS",
    "SGLANG_READS",
    "SPEC",
    "TOLERANCES",
]
