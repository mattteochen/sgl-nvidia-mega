# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3-Flash (``Glm5NextForConditionalGeneration``) megakernel spec for GB300 SM103.

Hard precision and numerical invariants enforced by this spec:
- Exact ``swiglu_limit = 10.0`` clamping in FP32 registers (upper gate clamp, symmetric up clamp).
- Pure FP8 KV cache (``fp8_e4m3``) and FP32 KDA recurrent state (``mamba_ssm_dtype="float32"``).
- Pure-BF16 NextN draft weights, activations, and LM head (no draft quantization).
- Lossless BF16 MoE combine (no FP8 MoE all-to-all combine).
"""

from __future__ import annotations

import importlib.util

try:
    from sglang.kernels.plugin_kernels.nvidia.spec import (
        Feature,
        MegakernelSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.megakernels.spec import (
        Feature,
        MegakernelSpec,
        Numerics,
        NumericsKind,
        Requirements,
    )

from sgl_nvidia_mega.glm5_next import (
    ARCHITECTURE,
    HF_CONFIG,
    MODEL_TYPE,
    env_bool,
    ll,
)
from sgl_nvidia_mega.glm5_next.runtime import build as _runtime_build
from sgl_nvidia_mega.glm5_next.runtime import (
    eager_steps_allowed,
)
from sgl_nvidia_mega.glm5_next.runtime import (
    model_disable_reasons as _runtime_model_disable_reasons,
)
from sgl_nvidia_mega.glm5_next.runtime import (
    slot_reasons,
)

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py": (
        "Feature",
        "SPECULATIVE_DECODING",
        "MULTI_NODE_TP",
        "KV_OFFLOAD",
        "PD_DISAGGREGATION",
        "MegakernelSpec",
        "Numerics",
        "NumericsKind",
        "TOLERANCE",
        "Requirements",
        "decode_graph_backends",
        "config_disable_reasons",
        "model_disable_reasons",
    ),
    "srt/model_executor/cuda_graph_config.py": ("decode", "backend", '"disabled"'),
    "srt/environ.py": (
        "envs",
        "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
        "SGLANG_GLM_NEXTN_MOE_PTPC",
    ),
    "srt/arg_groups/fields/*.py": (
        "cuda_graph_config",
        "kv_cache_dtype",
        "mamba_ssm_dtype",
        "moe_runner_backend",
        "dsa_decode_backend",
        "speculative_algorithm",
        "speculative_eagle_topk",
        "disable_cuda_graph",
        "disable_decode_cuda_graph",
    ),
}

API_VERSION = 4
TP_SIZES = frozenset({2, 4, 8})
ISAS = frozenset({"sm_103"})

SERVER_ARGS = {
    "kv_cache_dtype": frozenset({"fp8_e4m3"}),
    "mamba_ssm_dtype": frozenset({None, "float32"}),
    "moe_runner_backend": frozenset({"flashinfer_trtllm"}),
    "dsa_decode_backend": frozenset({None, "trtllm"}),
    "speculative_algorithm": frozenset({"EAGLE", "NEXTN"}),
    "speculative_eagle_topk": frozenset({1}),
}

# Named tolerances per kernel family against SGLang / TRT-LLM / FP32 references on SM103.
TOLERANCES = {
    # Exact swiglu_limit=10.0 clamping in FP32 registers on |x| > 10.0 inputs
    "moe.swiglu_clamp10.max_abs": 0.0,
    # Persistent SM103 NVFP4 MoE vs FlashInfer TRT-LLM MoE
    "moe.routed.cos_sim": 0.9999,
    "moe.routed.rel_l2": 5e-3,
    # Fused 1-shot sentinel AR + single-pass 4-stream mHC boundary
    "mhc.r_new.max_abs": 0.0,
    "mhc.x_normed.ulp": 2,
    "mhc.h_post.max_abs": 1e-5,
    # Cluster-split KDA verify & decode (FP32 recurrent state, lower_bound=-5.0)
    "kda.verify.out_max_abs": 1e-2,
    "kda.verify.ssm_max_abs": 1e-4,
    "kda.verify.conv_max_abs": 0.0,
    **ll.tolerances(),
}

NUMERICS = Numerics(kind=NumericsKind.TOLERANCE, tolerances=TOLERANCES)


def decode_graph_backends() -> frozenset[str]:
    """FULL decode CUDA graphs; eager steps also allowed under the parity test switch."""
    return frozenset({"full", "disabled"} if eager_steps_allowed() else {"full"})


REQUIREMENTS = Requirements(
    isas=ISAS,
    tp_sizes=TP_SIZES,
    dtypes=frozenset({"bfloat16"}),
    decode_graph_backends=decode_graph_backends(),
    server_args=SERVER_ARGS,
    # Text shape fields live in text_config (or top-level for flat configs);
    # text_config_reasons() checks every key in HF_CONFIG.
    hf_config={"model_type": MODEL_TYPE},
    env={},
)


def text_config_reasons(hf_config, fields=None) -> list[str]:
    """Return refusal reasons for pinned GLM-5.3-Flash text config fields that differ."""
    text = getattr(hf_config, "text_config", None) or hf_config
    keys = HF_CONFIG.keys() if fields is None else fields
    reasons: list[str] = []
    for key in keys:
        want = HF_CONFIG[key]
        got = getattr(text, key, None)
        if got != want:
            reasons.append(f"config.text_config.{key} {got!r} != required {want!r}")
    return reasons


def toolchain_reasons() -> list[str]:
    """Verify required SM103 kernel toolchains and validated CuTe DSL version."""
    reasons: list[str] = []
    for module, what in (
        ("cutlass", "CuTe DSL (nvidia-cutlass-dsl)"),
        ("flashinfer", "FlashInfer"),
        ("cuda.bindings", "the CUDA Python bindings"),
    ):
        if importlib.util.find_spec(module) is None:
            reasons.append(f"needs {what}")
    if not reasons:
        from sgl_nvidia_mega.glm5_next.sm103 import cutlass_supported

        ok, why = cutlass_supported()
        if not ok:
            reasons.append(why)
    return reasons


def precision_policy_reasons() -> list[str]:
    """Enforce pure-BF16 draft precision and lossless BF16 MoE combine."""
    from sglang.srt.environ import envs

    reasons: list[str] = []
    for env_name in ("SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE", "SGLANG_GLM_NEXTN_MOE_PTPC"):
        env_var = getattr(envs, env_name, None)
        if env_var is not None and env_var.get():
            reasons.append(
                f"{env_name} must be 0: GLM-5.3-Flash NextN draft must preserve "
                "pure-BF16 weights, activations, and LM head"
            )
    if env_bool("SGLANG_MB16_A2A_FP8_COMBINE"):
        reasons.append(
            "SGLANG_MB16_A2A_FP8_COMBINE must be 0: GLM-5.3-Flash requires lossless "
            "BF16 MoE combine"
        )
    return reasons


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    reasons = (
        toolchain_reasons()
        + slot_reasons()
        + precision_policy_reasons()
        + text_config_reasons(hf_config)
    )
    cg = getattr(cfg, "cuda_graph_config", None)
    decode_cg = getattr(cg, "decode", None) if cg is not None else None
    if getattr(decode_cg, "backend", None) == "disabled" and not eager_steps_allowed():
        reasons.append(
            "decode CUDA graphs are disabled: enable full decode CUDA graphs for "
            "GLM-5.3-Flash SM103 megakernels"
        )
    if getattr(cfg, "disable_cuda_graph", False) and not eager_steps_allowed():
        reasons.append("disable_cuda_graph must be False")
    if getattr(cfg, "disable_decode_cuda_graph", False) and not eager_steps_allowed():
        reasons.append("disable_decode_cuda_graph must be False")
    return reasons


def _model_disable_reasons(model, hf_config) -> list[str]:
    return _runtime_model_disable_reasons(model)


def _build(model, hf_config, ctx):
    return _runtime_build(model, ctx)


SPEC = MegakernelSpec(
    name="GLM-5.3-Flash",
    requires=REQUIREMENTS,
    features=frozenset(
        {
            Feature.SPECULATIVE_DECODING,
            Feature.MULTI_NODE_TP,
            Feature.KV_OFFLOAD,
            Feature.PD_DISAGGREGATION,
        }
    ),
    numerics=NUMERICS,
    # Target slots run live through prepared layer runtimes and HookRegistry hooks
    # inside SGLang's forward rather than replacing model.forward.
    max_rows=0,
    build=_build,
    api_version=API_VERSION,
    model_disable_reasons=_model_disable_reasons,
    config_disable_reasons=_config_disable_reasons,
)

__all__ = [
    "API_VERSION",
    "ARCHITECTURE",
    "ISAS",
    "NUMERICS",
    "REQUIREMENTS",
    "SERVER_ARGS",
    "SGLANG_READS",
    "SPEC",
    "TOLERANCES",
    "TP_SIZES",
    "precision_policy_reasons",
    "text_config_reasons",
    "toolchain_reasons",
]
