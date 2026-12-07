# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark kernels, registered as hooks on SGLang's own forward.

Each component replaces one call inside SGLang's forward -- a norm, an
attention call, a MoE finalize, a boundary reduction -- through
``sglang.srt.plugins.hook_registry``. Every one is opt-in and default off, so a
server that sets none of the ``MUSE_VR_*`` switches runs stock SGLang.

ORDER IS LOAD-BEARING. Several components hook the same call and must wrap each
other in a fixed order; the comments on COMPONENTS say which and why. Do not
sort this list.

A component that cannot engage -- a switch unset, a pinned SGLang source that
has moved, a model that does not match -- reports why and leaves SGLang stock.
It never half-engages: that is the difference between a run that is slower and
a run whose numbers cannot be trusted.

The components come in sets, by the GPU architecture they are built for
(``spec.COMPONENT_ISAS``): this package holds the GB300 set, ``muse_spark/sm107``
holds the Rubin set (``SM107``) and ``muse_spark/sm103`` the components built for
GB300 only (``SM103``); the loader imports each architecture set's code from its
folder. The loader reads the device's architecture once, through NVML, and
registers an architecture set only on an architecture that set is built for.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
from pathlib import Path

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/compile/paths.py": ("DEFAULT_INCLUDE",),
}


logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_OVERRIDE_INCLUDE = _HERE / "include"
# sha256 of python/sglang/kernels/jit/include/sgl_kernel/warp.cuh at the pinned SGLang revision
_UPSTREAM_WARP_SHA256 = (
    "a4dbbd6a40780cd5f7b815f001ead3b4dccb8cfdb3532937951ccf71a4a747a6",
    "264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db",
)
# sha256 of the same header once upstream carries the fix itself (SGLang PR #44137, on main): byte-identical to this
# plugin's copy without its attribution lines, so there is nothing to override
_UPSTREAM_WARP_FIXED_SHA256 = (
    "264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db"
)
_state: dict = {"engaged": None, "warp_fixed_upstream": False}

# Order matters; see the module docstring.
COMPONENTS = (
    "ctx_kv_counter",  # before nvfp4_kv: its context-function chain wraps the function this one installs (innermost)
    "nvfp4_kv",  # first after ctx_kv_counter: kv_draftwin's sizing hook wraps its per-token bytes
    "ar_attn_boundary",
    "pull_bounded",
    "verify_logits_gather",
    "ctx_proj_overlap",
    "ctx_proj_prefill",  # after ctx_proj_overlap: its projection hook takes only the tensor its SP exit handed out
    "spec_sample_split",
    "softmax_split",
    "draft_candidates",
    "draft_boundary",
    "draft_attn",
    "final_norm",
    "draft_kv_append",
    "input_norm",
    "verify_mk",  # own hook target (install_megakernel); wraps layer instances, outside every class-level hook
    "verify_attn",
    "kv4_dec",  # after verify_attn: its hook wraps verify_attn's
    "moe_ld",  # before moe_tail: wraps the experts' forward and the routed-MoE call
    "bf16_ldw",  # BF16-expert layers: wraps their weight preparation, TRT-LLM forward and the routed BF16 MoE call
    "moe_tail",
    "proj_publish",  # after moe_ld / moe_tail: rebinds the model module's pooler / unpooler call names and prepare_input
    "unorm_boundary",  # wraps FusedPostNormResidualPreNorm.forward_jit (the boundary kernel call itself)
    "fin2",
    "fin_2shot",  # after fin2 (exclusive with it): wraps the finalize op, MuseSpark1xMoE._forward_tp and its workspace setter
    "hb0_rr",  # after fin2: both wrap the finalize op; this one takes only the call right behind its expert kernel
    "mid_rs",  # after ar_attn_boundary, final_norm, input_norm and moe_ld: wraps their layer / model hooks
    "moe_tactic",
    "gemm_pick",  # after pool_tgv where present: wraps the shape rule it may already have wrapped
    "gemm_lt",  # after gemm_pick: takes only calls the (wrapped) rules leave to cuBLAS
    "prefill_moe_tactic",
    "prefill_moe_x",  # before sp_fp4_dispatch: that hook adds the per-token scales and calls this one
    "sp_gate",
    "o_rowshard",  # wraps the SP o_proj / QKV entry points and the model load (moves the o_proj slices at load)
    "fp8_prefill",  # after o_rowshard (its QKV path calls o_rowshard's join) and gemm_lt (its dispatch hook is outermost)
    "sp_combine_inplace",
    "pfin",  # wraps the finalize op's CuTe-DSL call (sp_combine_inplace only picks its destination)
    "rs_samem",  # after fp8_prefill: wraps its qkv all-gather (the fence it records) and SGLang's GEMM + reduce-scatter
    "small_extend_attn",
    "xattn_b",  # own extend-attention op; refuses to engage next to extend_attn / small_extend_attn / prefill_attn
    "sp_fp4_dispatch",
    "car_table",
    "prefill_attn",
    "prefill_qkn",
    "kv_draftwin",
    "draft_topk",
    "draft_head_lt",
    "verify_topk_sample",  # last: its hooks wrap the other components' hooks
)

# Components whose entry point is not called ``register``.
ENTRY: dict[str, str] = {
    "pull_bounded": "engage",
    "moe_tactic": "engage",
    "gemm_pick": "engage",
    "prefill_moe_tactic": "engage",
    "prefill_moe_x": "engage",
    "sp_gate": "engage",
    "sp_combine_inplace": "engage",
    "pfin": "engage",
    "small_extend_attn": "engage",
    "xattn_b": "engage",
    "sp_fp4_dispatch": "engage",
}

# The Rubin set: components whose code lives in muse_spark/sm107, built for the architectures spec.COMPONENT_ISAS lists
# for it. They keep their places in COMPONENTS.
SM107 = frozenset(
    {
        "ctx_kv_counter",
        "verify_logits_gather",
        "softmax_split",
        "draft_attn",
        "moe_ld",
        "bf16_ldw",
        "moe_tail",
        "proj_publish",
        "unorm_boundary",
        "fin2",
        "fin_2shot",
        "hb0_rr",
        "mid_rs",
        "moe_tactic",
        "prefill_moe_tactic",
        "prefill_moe_x",
        "o_rowshard",
        "fp8_prefill",
        "rs_samem",
        "car_table",
        "prefill_attn",
        "draft_topk",
        "draft_head_lt",
    }
)
SM107_PACKAGE = "sgl_nvidia_mega.muse_spark.sm107"

# The GB300-only set: components whose code lives in muse_spark/sm103, built for the architectures spec.COMPONENT_ISAS
# lists for it. verify_mk runs TensorRT-LLM's decode megakernel built for sm_103a there.
SM103 = frozenset({"verify_mk"})
SM103_PACKAGE = "sgl_nvidia_mega.muse_spark.sm103"

# spec.COMPONENT_ISAS key -> (members, package, name in the loader's reports)
ARCH_SETS = {
    "sm107": (SM107, SM107_PACKAGE, "Rubin"),
    "sm103": (SM103, SM103_PACKAGE, "sm103"),
}

_registered: dict[str, bool] | None = None


def _disabled(name: str) -> bool:
    return name in {
        x.strip()
        for x in os.environ.get("MUSE_VR_PLUGIN_DISABLE", "").split(",")
        if x.strip()
    }


def _capability() -> tuple[int, int] | None:
    """This node's GPU compute capability, or None. Read through NVML, so loading the components never initializes
    CUDA in the process."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            return int(major), int(minor)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - no NVML: the architecture is unknown
        return None


def _set_refusal(key: str) -> str | None:
    """Why architecture set ``key`` (``ARCH_SETS``) must not register on this node (None: it may). Read once per
    process, and only when some component setting is present."""
    from sgl_nvidia_mega.muse_spark.spec import COMPONENT_ISAS

    cc = _capability()
    isa = f"sm_{cc[0]}{cc[1]}" if cc else None
    if isa in COMPONENT_ISAS[key]:
        return None
    return (
        f"the {ARCH_SETS[key][2]} set is built for {sorted(COMPONENT_ISAS[key])}; "
        f"this device is {isa or 'unknown (no NVML)'}"
    )


def _sm107_refusal() -> str | None:
    """Why the Rubin set must not register on this node (None: it may)."""
    return _set_refusal("sm107")


def _engage_warp_redux_volatile() -> bool:
    if _disabled("warp_redux_volatile"):
        logger.warning(
            "muse_spark: warp_redux_volatile disabled by MUSE_VR_PLUGIN_DISABLE"
        )
        return False
    import sglang.kernels.jit.utils.compile.paths as paths

    upstream = Path(paths.DEFAULT_INCLUDE[-1]) / "sgl_kernel" / "warp.cuh"
    try:
        digest = hashlib.sha256(upstream.read_bytes()).hexdigest()
    except OSError as e:
        logger.error(
            "muse_spark: cannot read %s (%s); warp_redux_volatile NOT engaged",
            upstream,
            e,
        )
        return False
    if digest == _UPSTREAM_WARP_FIXED_SHA256:
        _state["warp_fixed_upstream"] = (
            True  # the installed header already has the fix: no override needed
        )
        return False
    if digest != _UPSTREAM_WARP_SHA256:
        logger.error(
            "muse_spark: %s sha256 %s does not match the pinned %s; warp_redux_volatile NOT engaged",
            upstream,
            digest[:16],
            _UPSTREAM_WARP_SHA256[:16],
        )
        return False
    inc = str(_OVERRIDE_INCLUDE)
    if inc not in paths.DEFAULT_INCLUDE:
        paths.DEFAULT_INCLUDE.insert(
            0, inc
        )  # in place: modules that imported the list see the change
    return True


def _settings_present() -> bool:
    """Whether some component setting (a MUSE_VR_* variable other than the loader's own) is present."""
    _infra = {"MUSE_VR_PLUGIN_SITE", "MUSE_VR_ENGAGE_DIR", "MUSE_VR_PLUGIN_DISABLE"}
    return any(k.startswith("MUSE_VR_") and k not in _infra for k in os.environ)


def register_all() -> dict[str, bool]:
    """Register every component once; returns name -> engaged.

    A component that raises is recorded as not engaged and SGLang stays stock
    for it: a failed opt-in must never take the server down.
    """
    global _registered
    if _registered is not None:
        return _registered
    if _state["engaged"] is None:
        from . import bed, sgl_compat

        # Engine modules that moved between SGLang layouts stay importable under the names components use. Only when
        # some MUSE_VR_* setting is present: a process with no component settings imports nothing extra.
        if _settings_present():
            try:
                aliases = sgl_compat.install_aliases()
                bed.report(
                    "sgl_compat",
                    True,
                    layout=sgl_compat.layout(),
                    aliases=sorted(aliases),
                )
                from . import sgl_shims

                sgl_shims.install()  # main layout at a checked revision only; records its own decision
            except Exception as e:  # noqa: BLE001 - components that need a missing alias step aside on their own
                bed.report(
                    "sgl_compat",
                    False,
                    layout=sgl_compat.layout(),
                    reason=f"{type(e).__name__}: {e}",
                )
        else:
            bed.report(
                "sgl_compat",
                False,
                layout=sgl_compat.layout(),
                reason="no component enabled",
            )
        _state["engaged"] = _engage_warp_redux_volatile()
        if _state["warp_fixed_upstream"]:
            bed.report(
                "warp_redux_volatile",
                False,
                reason="the installed warp.cuh already carries the fix",
            )
        else:
            bed.report("warp_redux_volatile", _state["engaged"])
    from sgl_nvidia_mega.muse_spark.components import bed

    # An architecture set registers only on an architecture it is built for; without any component setting nothing
    # can engage, so its modules are not imported then either.
    off = dict.fromkeys(ARCH_SETS, "no component enabled")
    if _settings_present():
        for key in ARCH_SETS:
            try:
                off[key] = _set_refusal(key)
            except Exception as e:  # noqa: BLE001 - this set stays off; the GB300 set registers as before
                off[key] = f"architecture check failed: {type(e).__name__}: {e}"
            if off[key] is not None:
                bed.report(key, False, reason=off[key])
    _registered = {}
    for name in COMPONENTS:
        # a name with one copy per architecture (verify_mk) comes from the set this node admits
        keys = [k for k, (members, _, _) in ARCH_SETS.items() if name in members]
        key = next((k for k in keys if off[k] is None), keys[0] if keys else None)
        if key is not None and off[key] is not None:
            _registered[name] = False
            continue
        module = (
            f"{ARCH_SETS[key][1]}.{name}" if key is not None else f"{__name__}.{name}"
        )
        try:
            mod = importlib.import_module(module)
            ok = bool(getattr(mod, ENTRY.get(name, "register"))())
        except Exception as e:  # noqa: BLE001 - a failed opt-in leaves SGLang stock
            bed.report(
                name, False, reason=f"registration failed: {type(e).__name__}: {e}"
            )
            ok = False
        _registered[name] = ok
    on = sorted(k for k, v in _registered.items() if v)
    logger.info(
        "muse_spark: %d of %d components engaged: %s", len(on), len(COMPONENTS), on
    )
    return _registered
