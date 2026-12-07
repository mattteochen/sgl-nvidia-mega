# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""verify_mk: TensorRT-LLM's Muse Spark decode megakernel on layers 1-60 of the TP8 one-request target-verify step.

TensorRT-LLM wrote the kernel for Rubin (sm_107a); this copy builds it for GB300 (sm_103a, ``ARCHS``): one CTA per SM
of its 152, every launch planned for Rubin's 212 CTAs and folded onto them (sm103/README.md).

Opt-in with ``MUSE_VR_VERIFY_MK=1`` (default off). The kernel and its host code are TensorRT-LLM's
(``sm103/trtllm_ab93b78``, sm103/README.md); this package runs them on SGLang's model, KV cache and TP group:

* ``facades``: TensorRT-LLM-shaped views of SGLang's decoder layers, and the replicated expert stacks;
* ``comm``: the cross-GPU workspaces on SGLang's TP group (torch symmetric memory with multicast) in place of
  TensorRT-LLM's ``McastGPUBuffer`` and MPI communicator;
* ``kv``: SGLang's paged FP8 KV buffers and page tables as the kernel's TMA maps and parameters;
* ``runtime``: ``SgMegakernel``, TensorRT-LLM's ``ServedMegakernel`` with SGLang's buffers and per-forward decision.

``register`` adds an AROUND hook on SGLang's ``install_megakernel``, which the model runner calls after loading the
model and its post-load transforms and before sizing the KV cache, so the weight packs come out of the KV budget. On the
target model the hook:

1. checks the server (``refusals``: device, parallelism, KV cache, draft width, conflicting components, the model) and
   builds the layer facades, then agrees with every rank: any refusal or error fails the boot on every rank (an opted-in
   server never runs these layers stock);
2. builds the kernels, the workspaces and the weight packs (``runtime.SgMegakernel.prepare``, collective);
3. wraps the decoder layers' instances (an instance ``forward``, outside every class-level hook): layer 0 decides
   whether the forward runs the kernel (``begin_sg``) and then runs as before; layers 1-60 launch their kernel on such a
   forward and run as before on any other (prefill, other batch shapes). The kernel also writes the DFlash taps of
   layers 1-60 (TensorRT-LLM's capture, ``_wrap_taps``), so the layer loop makes no copy
   kernel between two launches; when every capture is such a tap, the forward hands over the taps' buffer itself, which
   is their concatenation, so no copy runs before the LM head either;
4. adds a capture tail hook that fails the boot when the one-request verify graph is captured without the kernel.

The kernel computes layers 1-60 in place of SGLang's code for them, and reads SGLang's FP8 KV pool through the trtllm_mha
backend's verify-graph metadata: ``SGLANG_MIRRORS`` lists that SGLang code with its digest, so a change to it fails
``test/unit/test_contract.py`` until it is read and the kernel is checked against it.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Callable, List

import torch

from ...components import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType", "register", "AROUND"),
    "srt/kernel_plugins/nvidia/binding.py|srt/megakernels/runtime.py": (
        "install_megakernel",
        "install_megakernel(model)",
        "install_megakernel(capture_tail_hooks)",
        "install_megakernel(is_draft)",
    ),
    "srt/runtime_context.py": ("get_parallel", "get_server_args"),
    "srt/environ.py": ("envs", "SGLANG_USE_HND_KVCACHE"),
    "srt/arg_groups/fields/*.py|srt/server_args.py": (
        "page_size",
        "kv_cache_dtype",
        "speculative_num_draft_tokens",
        "enable_unified_memory",
    ),
    "srt/distributed/parallel_state.py": ("get_tp_group",),
    "srt/models/muse_spark.py": ("layers_to_capture",),
}

# The SGLang code the kernel computes in place of layers 1-60 of the one-request verify step, the weight layout it reads
# and the verify graph's KV metadata it addresses SGLang's pool with (test/unit/test_contract.py pins each digest against
# the supported SGLang). The kernel's arithmetic is TensorRT-LLM's: a change here is read and checked against it.
SGLANG_MIRRORS = {
    # A digest marked "with the Hopper paths" is SGLang's code with its Hopper-only branches added
    # (SGLANG_MUSE_SPARK_HOPPER_KERNELS on sm_90); the code GB300 runs is the same in both.
    # the decoder layer: norms, the attention and MoE calls, the residual connections, the boundary to the next layer
    "srt/models/muse_spark.py:MuseSpark1xDecoderLayer.forward": (
        "51e40503e316c464",
        "5988d557633cfd02",  # with the Hopper paths
    ),
    "srt/models/muse_spark.py:MuseSpark1xDecoderLayer.self_attn_input_norm": "a9a5fc977cd2bbee",
    # attention: QKV, the q / k norms, RoPE on the sliding-window layers, the FP8 KV store, attention, o_proj
    "srt/models/muse_spark.py:MuseSpark1xAttention.forward": (
        "68d6e28fc80defe8",
        "b0c79fc5de18b7f3",  # with the Hopper paths
    ),
    "srt/models/muse_spark.py:MuseSpark1xAttention._fused_kv_store": (
        "a2a4beb31ffa8901",
        "f875ef4966498a40",  # with the HND pages' branch (SGLANG_USE_HND_KVCACHE, refused)
    ),
    # MoE: the FP32 router, routing, pooler, the NVFP4 experts and their finalize, unpooler
    "srt/models/muse_spark.py:MuseSpark1xRouter.forward": "a662bcde1176fec9",
    "srt/models/muse_spark.py:MuseSpark1xMoE.forward": "72a174aadac5ceae",
    "srt/models/muse_spark.py:MuseSpark1xMoE._forward_tp": "1c1aa0fe77681cd0",
    "srt/models/muse_spark.py:MuseSpark1xMoE._routing_op": "e7ed728a5c049f72",
    "srt/models/muse_spark.py:MuseSpark1xMoE._forward_experts": (
        "04c56c86a0d682b6",
        "2db2074831f3a957",  # with the Hopper paths
    ),
    "srt/models/muse_spark.py:MuseSpark1xMoE._reduce_and_unpool": (
        "84d2840940f3c49b",
        "8a39713dfb4fa56e",  # with the Hopper paths
    ),
    "srt/layers/muse_spark/muse_spark_fp4_moe.py:MuseSpark1xFp4Experts.forward": "91894bd01765279d",
    "srt/layers/muse_spark/muse_spark_fp4_moe.py:MuseSpark1xFp4Experts.prepare_input": "2c05166d10dbdde1",
    "srt/layers/muse_spark/muse_spark_fp4_moe.py:finalize_with_post_expert_norm": "a3ee37c3b9b8b7cf",
    # the trtllm-gen layout of the experts' weights and scales, which the kernel's expert stacks read in place
    "srt/layers/muse_spark/muse_spark_nvfp4_moe.py:_align_fp4_moe_weights_for_flashinfer_trtllm": "ad585a11e32ca03c",
    # the norms (the kernel adds the gain centre 1) and the norm-preserving residual connections' coefficients
    "srt/layers/muse_spark/muse_spark_layers.py:MuseSpark1xRMSNorm.forward": "2a752d49967ac881",
    "srt/layers/muse_spark/muse_spark_layers.py:MuseSpark1xRMSNorm._get_effective_weight": "5370be14deb41111",
    "srt/layers/muse_spark/muse_spark_layers.py:MuseSpark1xNormPreservingResidualConnection._coefficients": (
        "2d2847a74548c622"
    ),
    "srt/layers/muse_spark/muse_spark_layers.py:MuseSpark1xNormPreservingResidualConnection.forward": (
        "637fe0b9238b8bdb"
    ),
    # the text model's layer loop and its DFlash capture (the kernel writes the taps of layers 1-60)
    "srt/models/muse_spark.py:MuseSpark1xModel.forward": (
        "5a17d5920ad718b9",
        "c21c1ab2e240f10a",  # with the Hopper paths
    ),
    # the verify graph's page tables, KV lengths and SWA write locations, as the kernel reads them
    "srt/layers/attention/trtllm_mha_backend.py:TRTLLMHAAttnBackend._build_cuda_graph_metadata": "b540ff4de3925ba4",
    "srt/layers/attention/trtllm_mha_backend.py:TRTLLMHAAttnBackend._apply_cuda_graph_metadata": (
        "d95fbc8a808ed9d5",
        # sgl-project/sglang#53257 changes only the ENCODER_ONLY draft's expanded page table;
        # verify_mk reads the target's base full/SWA page tables and KV lengths, unchanged.
        "e890a1f7ad39e087",
    ),
    "srt/layers/attention/trtllm_mha_backend.py:TRTLLMHAAttnBackend._fill_page_table_device": "e6551636b235cb8c",
    "srt/layers/attention/trtllm_mha_backend.py:TRTLLMHAAttnBackend._get_layer_page_table": "2a2d3e0c63990341",
    "srt/layers/attention/trtllm_mha_backend.py:TRTLLMHAAttnBackend._get_layer_cache_loc": "9253a58925623e0c",
}

logger = logging.getLogger(__name__)

NAME = "verify_mk"  # env MUSE_VR_VERIFY_MK
# SGLang's install_megakernel at its original location; sgl_compat resolves where the installed SGLang has it
TARGET = "sglang.srt.megakernels.runtime.install_megakernel"
LAYERS = 62
DRAFT_TOKENS = 8
#: Compute capability -> (build target, SMs), GB300 only: the kernel launches one CTA per SM, and the build is laid out
#: for that SM count (the vendored ``library.ARCH_CTAS``).
ARCHS = {(10, 3): ("sm_103a", 152)}

#: Components that would spend memory on layers 1-60 of the verify step, which the kernel replaces, or change what those
#: layers write (mid_rs keeps the residual stream split by rows between layers), and moe_ld, whose expert placements the
#: kernel's expert stacks rebind; the kernel refuses a server that opts in to one of them.
CONFLICTS = ("full_attn_wide", "mid_rs", "moe_ld", "moe_tail")


def enabled() -> bool:
    return bed.enabled(NAME)


def register() -> bool:
    if not enabled():
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from ...components import sgl_compat

    target = sgl_compat.target(TARGET)
    HookRegistry.register(target, _around_install, HookType.AROUND)
    bed.report(NAME, True, target=target)
    return True


def _around_install(original: Callable, *args, **kwargs):
    out = original(
        *args, **kwargs
    )  # SGLang's own megakernel API (off unless --enable-nvidia-megakernel)
    if not kwargs.get("is_draft", True):
        install(kwargs["model"], kwargs["capture_tail_hooks"])
    return out


def refusals(lm) -> List[str]:
    """Why this server cannot take the kernel (empty: it can). Host-only and the same on every rank."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel, get_server_args

    reasons = []
    cap = tuple(torch.cuda.get_device_capability())
    if cap not in ARCHS:
        reasons.append(
            f"compute capability {cap} (the kernel is built for "
            + " and ".join(target for target, _ in ARCHS.values())
            + ")"
        )
    else:
        target, sms = ARCHS[cap]
        got = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        if got != sms:  # one CTA per SM: the build's plan holds exactly this many
            reasons.append(f"{got} SMs (the {target} build is laid out for {sms})")
    par = get_parallel()
    sizes = dict(
        tp=par.tp_size, ep=par.moe_ep_size, attn_tp=par.attn_tp_size, pp=par.pp_size
    )
    if sizes != dict(tp=8, ep=8, attn_tp=8, pp=1):
        reasons.append(
            f"parallelism {sizes} (the kernel runs TP8 = EP8, no attention DP, no PP)"
        )
    elif (
        par.moe_ep_rank != par.tp_rank
    ):  # the own expert window is the TP rank's (facades.fill_expert_stacks)
        reasons.append(f"EP rank {par.moe_ep_rank} on TP rank {par.tp_rank}")
    args = get_server_args()
    page, kv_dtype = (
        getattr(args, "page_size", None),
        str(getattr(args, "kv_cache_dtype", None)),
    )
    if page != 128 or kv_dtype != "fp8_e4m3":
        reasons.append(
            f"KV cache {kv_dtype} with pages of {page} (the kernel reads fp8_e4m3 pages of 128)"
        )
    if getattr(args, "enable_unified_memory", False):
        reasons.append(
            "unified memory (its pool interleaves the layers in each token row; the kernel reads each layer's pages)"
        )
    if envs.SGLANG_USE_HND_KVCACHE.get():
        reasons.append(
            "HND KV pages, SGLANG_USE_HND_KVCACHE (the kernel stores and reads [slots][heads][64] rows)"
        )
    draft = getattr(args, "speculative_num_draft_tokens", None)
    if draft != DRAFT_TOKENS:
        reasons.append(
            f"{draft} draft tokens (the kernel verifies {DRAFT_TOKENS} rows)"
        )
    conflicts = [f"MUSE_VR_{name.upper()}" for name in CONFLICTS if bed.enabled(name)]
    if conflicts:
        reasons.append(
            "opted in to a component this kernel replaces: " + " ".join(conflicts)
        )
    if lm is None:
        reasons.append("no MuseSpark1xModel in the model")
    elif len(lm.layers) != LAYERS:
        reasons.append(f"{len(lm.layers)} decoder layers")
    return reasons


def _text_model(model: torch.nn.Module):
    for module in model.modules():
        if type(module).__name__ == "MuseSpark1xModel":
            return module
    return None


def install(model: torch.nn.Module, capture_tail_hooks: list) -> None:
    """Build the kernel for ``model``'s text decoder on every TP rank and route its verify forward through it, or
    raise on every rank. Collective over the TP group."""
    from sglang.srt.distributed.parallel_state import get_tp_group

    from ..trtllm_ab93b78.megakernel import library, serving
    from . import comm as sg_comm
    from . import facades, runtime

    lm = _text_model(model)
    if getattr(lm, "_verify_mk", None) is not None:
        return
    group = get_tp_group()
    comm = sg_comm.TpComm(group.cpu_group)
    rank = comm.Get_rank()
    mode = runtime.MODE

    # Each phase ends in an agreement, so a rank that fails alone raises with all the others, and the collective phases
    # (the expert stacks, the build) start only when every rank is ready for them.
    layers = _phase(comm, rank, "checks", lambda: _checked_facades(lm, facades))
    free_before = torch.cuda.mem_get_info()[0]
    stacks = _phase(
        comm,
        rank,
        "expert stacks",
        lambda: facades.fill_expert_stacks(layers, group.device_group, rank),
    )
    capability = tuple(torch.cuda.get_device_capability())
    mapping = runtime.mapping_of(rank, group.local_rank)
    _phase(
        comm,
        rank,
        "kernel checks",
        lambda: _raise_on(serving.refusals(capability, mapping, layers)),
    )
    # Every rank loads the library before the vendored prepare (rank 0 builds there, then a barrier): one rank builds
    # under torch's file lock in TORCH_EXTENSIONS_DIR while the others wait outside any collective (gloo times out).
    _phase(comm, rank, "compile", lambda: library.library(mode))
    mk = runtime.SgMegakernel(layers, rank, group.local_rank, comm, mode=mode)
    mk.prepare()  # collective; it raises alike on every rank or hangs in the vendored barrier
    used = (free_before - torch.cuda.mem_get_info()[0]) / 2**30
    _phase(
        comm,
        rank,
        "build",
        lambda: _raise_on([] if mk.kernels is not None else ["not built"]),
    )
    taps = _wrap_taps(lm, mk)
    _wrap_layers(lm, mk, taps)
    capture_tail_hooks.append(_capture_check(mk))
    lm.__dict__["_verify_mk"] = (
        mk  # not an nn.Module attribute: nothing joins the state dict
    )
    bed.report(
        NAME + ":install",
        True,
        layers=f"{mk.indices[0]}-{mk.indices[-1]}",
        mode=mode,
        taps=sorted(mk.taps),
    )
    logger.info(
        "[verify_mk] rank %d: installed on layers %d-%d (%s, kernel taps %s): %.2f GiB device memory, "
        "expert replicas %.2f GiB (%.2f expected)",
        rank,
        mk.indices[0],
        mk.indices[-1],
        mode,
        sorted(mk.taps),
        used,
        stacks["grown_gib"],
        stacks["expected_gib"],
    )


def _raise_on(reasons: List[str]) -> None:
    if reasons:
        raise ValueError("; ".join(reasons))


def _checked_facades(lm, facades):
    _raise_on(refusals(lm))
    return facades.text_layers(lm)


def _phase(comm, rank: int, what: str, fn: Callable):
    """``fn()`` on every rank, then an agreement: any rank's exception raises on every rank."""
    from . import comm as sg_comm

    out, error = None, ""
    try:
        out = fn()
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        logger.exception("[verify_mk] rank %d: %s", rank, what)
    sg_comm._agree(comm, error, f"[verify_mk] {what}")
    return out


def _wrap_layers(lm, mk, taps=None) -> None:
    """Instance ``forward`` of layers 0..60 (``MuseSpark1xDecoderLayer.forward``'s arguments and result); ``taps``: the
    state of ``_wrap_taps``, which layer 0 tells whether this forward runs the kernel."""
    first = lm.layers[0]
    original0 = first.forward

    def layer0_forward(positions, stream, attn_input, forward_batch):
        ran = mk.begin_sg(forward_batch, positions, stream, attn_input)
        if taps is not None:
            taps.on = bool(ran)
        return original0(positions, stream, attn_input, forward_batch)

    first.forward = layer0_forward
    for index in mk.indices:
        layer = lm.layers[index]

        def forward(
            positions,
            stream,
            attn_input,
            forward_batch,
            _index=index,
            _original=layer.forward,
        ):
            if mk.current is None:
                return _original(positions, stream, attn_input, forward_batch)
            return mk.run_layer(_index, attn_input, stream)

        layer.forward = forward


class _Taps(list):
    """The text model's ``layers_to_capture`` with the kernel's taps armed: on a forward that runs the kernel
    (``state.on``), a layer the kernel taps is not in it, so the layer loop makes no copy of that layer's stream."""

    def __init__(self, layers, state):
        super().__init__(layers)
        self.state = state

    def __contains__(self, index) -> bool:
        if self.state.on and index in self.state.mk.taps:
            return False
        return super().__contains__(index)


def _wrap_taps(lm, mk) -> SimpleNamespace:
    """The kernel writes the DFlash taps of layers 1-60 (``SgMegakernel.enable_taps``) and the text model's instance
    ``forward`` returns them in place of the layer loop's copies, each a stream-ordered kernel between two launches that
    ends their PDL overlap. Same tensors (``bf16(stream)``, rounded to nearest even in both) and the same order: the
    requested layers, ascending.

    When every requested layer is a kernel tap, the taps are ``tap_buf``'s column blocks in order, so SGLang's
    concatenation of them (``pack_aux_hidden_states``, one copy kernel before the LM head) would be ``tap_buf`` byte for
    byte. The forward then returns ``tap_buf`` itself as the packed capture, which SGLang passes on unchanged. Its
    lifetime is the concatenation's: the DFlash worker consumes the verify's capture within the step, and only the next
    verify forward on the kernel rewrites ``tap_buf``."""
    state = SimpleNamespace(on=False, mk=mk, packed=0)
    mk.enable_taps()
    original = lm.forward

    def forward(*args, **kwargs):
        if not isinstance(
            lm.layers_to_capture, _Taps
        ):  # set_dflash_layers_to_capture assigns a plain list
            lm.layers_to_capture = _Taps(lm.layers_to_capture, state)
        state.on = False  # layer 0 sets it when this forward runs the kernel
        out = original(*args, **kwargs)
        on, state.on = state.on, False
        requested = sorted(set(lm.layers_to_capture))
        if not on or not any(index in mk.taps for index in requested):
            return out
        hidden, aux = out if isinstance(out, tuple) else (out, [])
        if [mk.taps.get(index) for index in requested] == list(range(len(mk.taps))):
            if not state.packed:
                logger.info(
                    "[verify_mk] rank %s: packed DFlash capture: tap_buf %s handed over in place of the "
                    "concatenation of the taps of layers %s",
                    getattr(mk, "rank", "?"),
                    list(getattr(mk.tap_buf, "shape", ())),
                    requested,
                )
            state.packed += 1
            return hidden, mk.tap_buf
        rest = iter(aux)  # the loop's own taps, ascending
        return hidden, [
            mk.tap(index) if index in mk.taps else next(rest) for index in requested
        ]

    lm.forward = forward
    return state


def _capture_check(mk) -> Callable:
    """A capture tail hook (``capture_hook(runner, out, forward_batch, num_tokens)``, after every warm-up and capture
    forward): the one-request verify graph must run the kernel. Every rank decides alike, so every rank raises."""

    def check(runner, out, forward_batch, num_tokens) -> None:
        mode = forward_batch.forward_mode
        if (
            mode.is_target_verify()
            and forward_batch.batch_size == 1
            and num_tokens == DRAFT_TOKENS
        ):
            if mk.last_refusal:
                raise RuntimeError(
                    f"[verify_mk] the one-request verify graph would run layers 1-60 stock: {mk.last_refusal}"
                )

    return check
