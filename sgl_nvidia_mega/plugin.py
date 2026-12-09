# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The SGLang plugin entry point: it registers the megakernel specs with SGLang's
``sglang.kernels.plugin_kernels.nvidia``, which runs them on a server started with
``--enable-nvidia-megakernel``."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

# SGLang's server flag that turns the megakernel on
FLAG_CLI = "--enable-nvidia-megakernel"

# HF architecture -> its spec, by "module:attribute" (imported only with the flag)
SPECS = (
    ("DeepseekV4ForCausalLM", "sgl_nvidia_mega.deepseek_v41.spec:SPEC"),
    # the DSpark draft: SGLang's forward, the megakernel's folded proposal
    ("DeepseekV4ForCausalLMDSpark", "sgl_nvidia_mega.deepseek_v41.draft:SPEC"),
    ("Qwen3_5MoeForConditionalGeneration", "sgl_nvidia_mega.qwen3_5.spec:SPEC"),
    # The MTP draft offers EAGLE draft-loop and draft-extend entries.
    ("Qwen3_5ForCausalLMMTP", "sgl_nvidia_mega.qwen3_5.draft:SPEC"),
    ("KimiK3ForConditionalGeneration", "sgl_nvidia_mega.kimi_k3.spec:SPEC"),
    # GLM-5.3 and GLM-5.2: the MTP target verify step (TP16 on Rubin: glm5_3/sm107)
    ("GlmMoeDsaForCausalLM", "sgl_nvidia_mega.glm5_3.spec:SPEC"),
    # the NextN draft (ModelConfig names a GLM draft's architecture this way)
    ("GlmMoeDsaForCausalLMNextN", "sgl_nvidia_mega.glm5_3.draft:SPEC"),
    # GLM-5.3-Flash (hybrid KDA + DSA/MLA + 4-stream mHC + NVFP4 MoE with swiglu_limit=10.0)
    ("Glm5NextForConditionalGeneration", "sgl_nvidia_mega.glm5_next.spec:SPEC"),
    ("Glm5NextForConditionalGenerationNextN", "sgl_nvidia_mega.glm5_next.draft:SPEC"),
    ("MuseSparkForConditionalGeneration", "sgl_nvidia_mega.muse_spark.spec:SPEC"),
    # MiniMax-M3.1-Flash (NVFP4) and its DSpark draft
    (
        "MiniMaxM3SparseForConditionalGeneration",
        "sgl_nvidia_mega.minimax_m31.spec:SPEC",
    ),
    ("DSparkMiniMaxDraftModel", "sgl_nvidia_mega.minimax_m31.draft:SPEC"),
    # Qwen3.8: the executor owns the target's and the MTP draft's forward.
    ("Qwen4ExpForConditionalGeneration", "sgl_nvidia_mega.qwen3_8.spec:SPEC"),
    ("Qwen4ExpForCausalLMMTP", "sgl_nvidia_mega.qwen3_8.spec:DRAFT_SPEC"),
    # Kimi K3.1: the DFlash target verify step and the sparse decode step
    ("KimiK31ForConditionalGeneration", "sgl_nvidia_mega.kimi_k31.spec:SPEC"),
    # the Kimi K3.1 DFlash drafts: their decoder layers on the megakernel chain. Both
    # architectures share SGLang's DFlash backbone (DFlashDraftModel.forward); they differ
    # only in the proposal head (selector, or the Domino transformer corrector).
    ("DFlash2DraftModel", "sgl_nvidia_mega.kimi_k31.draft.serving:SPEC"),
    ("DFlash2DominoDraftModel", "sgl_nvidia_mega.kimi_k31.draft.serving:SPEC"),
)

# Test only: with SGLANG_NVIDIA_MEGAKERNEL_PARITY_SORT_TOPK=1, the composition check
# sorts the sparse attention indices in both forwards (their emission order varies)
PARITY_SORT_ENV = "SGLANG_NVIDIA_MEGAKERNEL_PARITY_SORT_TOPK"
TEST_HOOKS = (
    (
        "sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend.forward",
        "AROUND",
        "sgl_nvidia_mega.deepseek_v41.runtime.parity:around_attention_forward",
    ),
)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # the entry point name pyproject.toml declares (test/unit/test_plugin.py)
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py": (
        '"nvidia_megakernel"',
        "register",
        "register(architecture)",
        "register(path)",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType", "register", "AROUND"),
}


def register() -> None:
    """SGLang's plugin loader calls this in every process, before any model is built."""
    try:
        import sglang.kernels.plugin_kernels.nvidia.spec as megakernels
    except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
        try:
            import sglang.srt.megakernels.spec as megakernels
        except ImportError:
            logger.warning("sgl-nvidia-mega: this SGLang has no megakernel interface")
            return
    for architecture, path in SPECS:
        megakernels.register(architecture=architecture, path=path)
    # DeepSeek-V4.1: the KV layout it takes for one-request serving, chosen at
    # argument resolution when the user leaves it unset
    from sgl_nvidia_mega.deepseek_v41 import serving

    serving.register()
    # Muse Spark's kernels hook SGLang's own forward rather than replacing a
    # whole step; each is opt-in and default off, so this is a no-op unless a
    # MUSE_VR_* switch is set.
    try:
        from sgl_nvidia_mega.muse_spark.components import register_all
    except ImportError:
        pass
    else:
        register_all()
    if os.environ.get(PARITY_SORT_ENV) == "1":
        import pkgutil

        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        for target, kind, hook in TEST_HOOKS:
            HookRegistry.register(target, pkgutil.resolve_name(hook), HookType[kind])
    from sgl_nvidia_mega.spec_step import switches

    if switches.any_enabled():
        from sgl_nvidia_mega.spec_step import hooks

        hooks.register()
