# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Portions Copyright 2023-2024 SGLang Team (Apache-2.0)
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v2.py (DeepseekV2DecoderLayer.forward),
# python/sglang/srt/layers/attention/dsa_backend.py (DeepseekSparseAttnBackend.forward_decode).
"""Attention of the GLM-5.3 NextN draft layer in steps, and the draft layer's
forward with its attention in steps.

``DraftAttention`` is the verify step group (``attention.step.AttentionStep``): a
draft forward takes its branches in DRAFT_EXTEND_V2, and in its DECODE passes the
sparse MLA of the DSA backend's ``forward_decode`` (the full cache lengths, and no DP
padding rows: the draft spec refuses DP attention, so a DECODE pass whose rows differ
from the attention metadata's batch is a refusal).
The stock DECODE prologue also overlaps ``q_b_proj`` with the indexer on a side
stream; the served draft runs the fused prologue instead, and the stock bodies
compute the same values on one stream. ``decoder_layer_forward`` is
``DeepseekV2DecoderLayer.forward`` (main af856717) with the attention called
through a step group; on the stock bodies it is bitwise equal to the stock draft
layer (the draft replica test checks it in both modes). With slot
``draft_rowselect`` it runs the MLP on the draft extend's ``select_index`` rows only
(``select_rows``), with the attention through a step group or SGLang's own.

``DraftFusedAttention`` serves the attention family's MLA prologue in every draft
pass and its q_a / kv_a GEMM (with the indexer key / head-gate projection) in the
draft extend at up to 8 rows; with ``SGLANG_NVIDIA_MEGAKERNEL_GLM_DRAFT_SPARSE_MLA=1``
(default off) also its sparse MLA and value up-projection in every draft pass; the indexer query and the indexer stay
stock. The draft layer has its own weights and KV pool, hence its own
``AttentionGlue``; compiled forms are shared with the target through the compile
cache.

The family's sparse MLA reads the top-k ids as physical cache rows, as the stock
call does (the fused top-k page table), and takes no cache lengths: the stock
kernel's lengths only bound rows the ids already list (a -1 id is skipped by both),
so the draft decode's full cache lengths and the draft extend's verify lengths read
the same rows. A draft decode pass reuses the draft extend's top-k (the MTP
index-share carry) with either kernel.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import List, NamedTuple, Optional

import torch

from sgl_nvidia_mega.glm5_3.attention.fused import (
    TOPK,
    AttentionGlue,
    FusedAttention,
    kernel_rows,
)
from sgl_nvidia_mega.glm5_3.attention.step import AttentionStep, StepContext
from sgl_nvidia_mega.glm5_3.runtime import DerivedWeights

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "dsa",
        "dcp_size",
        "use_fused_topk",
    ),
    "srt/model_executor/runner_utils/capture_mode.py": (
        "get_capture_attention_variant",
    ),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": ("clear_attn_inputs",),
    "srt/layers/layer_boundary/residual/access.py": ("buffer",),
    # slot draft_rowselect: the residual stream of the draft forward
    "srt/layers/layer_boundary/residual/batch.py": ("stream_of",),
    "srt/layers/layer_boundary/residual/stream.py": (
        "residual",
        "pending",
        "write",
    ),
    "srt/layers/moe/moe_runner/base.py": ("moe_output_buffer_ctx", "inplace"),
    "srt/layers/moe/fused_moe_triton/layer.py": ("moe_runner_config",),
    # the replaced model's modules (and the residual module as the layer imports it)
    "srt/models/deepseek_v2.py": (
        "residual_access",
        "DeepseekV2MoE",
        "attn_boundary",
        "ffn_boundary",
        "_resolve_gfx95_quant_format",
        "maybe_use_decode_attn_tp",
        "self_attn",
        "o_proj",
        "mlp",
        "experts",
        "q_lora_rank",
        "use_dsa",
    ),
    "srt/models/deepseek_common/attention_forward_methods/forward_mla.py": (
        "should_run_indexer",
    ),
    "srt/layers/attention/dsa_backend.py": ("cache_seqlens_int32",),
    "srt/layers/layer_boundary/*.py": (
        "prepare",
        "finish",
        "exit",
        "input_on_attn_tp_slices",
    ),
}

# The SGLang function bodies this module's stock steps copy, by the digest of their
# code (test/unit/test_contract.py pins them)
SGLANG_MIRRORS = {
    # before and after sgl-project/sglang#46857 (an assert under CP decode attention
    # TP, which the spec refuses)
    "srt/models/deepseek_v2.py:DeepseekV2DecoderLayer.forward": (
        "228c19b34f667210",
        "900db5edf6e80c13",
    ),
    # before and after sgl-project/sglang#44322 (a ROCm decode context parallel
    # branch) and sgl-project/sglang#46990 (the KV through the pool's layer router:
    # on the DSA pool, the same set_mla_kv_buffer and get_key_buffer calls)
    "srt/layers/attention/dsa_backend.py:DeepseekSparseAttnBackend.forward_decode": (
        "52e50cfcdda18bea",
        "35f75d4c546f4c15",
        # sgl-project/sglang#48602 (the raw-FP8 layout check also admits Prims-TS),
        # #40328 (the KV store through KVWriteLoc.for_layer: the batch loc for self-
        # attention, as the step stores) and #48414 (FlashMLA Q padding, DCP partials)
        "57de1662b8b623f2",
        # sgl-project/sglang#47309 (an asm_q8 flag for the ROCm aiter sparse MLA)
        "43117a356fe7395e",
    ),
}


@dataclass
class DraftStepContext(StepContext):
    """``StepContext`` of one draft forward."""

    # Whether this forward's draft layer runs its own indexer (the NextN layer
    # does whenever no top-k carry is passed in: should_run_indexer).
    run_indexer: Optional[bool] = None


class DraftAttention(AttentionStep):
    """The verify attention steps, plus the DECODE-mode sparse MLA of a draft
    forward. Kernel overrides of the draft layer subclass this group."""

    def forward(self, layer, x, prev_topk_indices, step: DraftStepContext):
        step.run_indexer = layer.self_attn.should_run_indexer(prev_topk_indices)
        if step.forward_batch.forward_mode.is_decode():
            # Stock tests is_decode_or_idle(); IDLE batches need DP attention, which
            # the draft spec refuses, so is_decode() selects the same branches.
            _check_decode_branches(layer.self_attn, step.view)
        return super().forward(layer, x, prev_topk_indices, step)

    def check_mode(self, attn, mode) -> None:
        # the verify branches in DRAFT_EXTEND_V2; a DECODE pass was checked in
        # forward, on the step's view
        if not (mode.is_decode() or mode.is_draft_extend_v2()):
            raise RuntimeError(
                f"DraftAttention serves draft-extend-v2 and decode forwards only "
                f"(got {mode})"
            )

    def sparse_mla_seq_lens(self, metadata, step: DraftStepContext, rows: int):
        """DECODE (forward_decode, is_prefill False): the full cache lengths, and the
        rows equal to the metadata's batch (SGLang trims eager DP padding rows, which
        the draft spec's refusal of DP attention rules out)."""
        if not step.forward_batch.forward_mode.is_decode():
            return super().sparse_mla_seq_lens(metadata, step, rows)
        seq_lens = metadata.cache_seqlens_int32
        if seq_lens.shape[0] != rows:
            raise RuntimeError(
                f"draft decode: {rows} query rows for an attention batch of "
                f"{seq_lens.shape[0]} (DP padding rows are not served)"
            )
        return seq_lens


def _decode_problems(view, attn=None) -> List[str]:
    """The configurations the DECODE copy (and the draft prologue) do not cover;
    ``view`` is the running forward's ForwardView."""
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        get_capture_attention_variant,
    )

    dsa = view.dsa
    variant = get_capture_attention_variant()
    problems = [] if variant is None else [f"capture attention variant {variant!r}"]
    if dsa is not None and dsa.dcp_size > 1:
        problems.append("decode context parallelism")
    if dsa is None or not dsa.use_fused_topk:
        problems.append("no fused top-k page table")
    if attn is not None and (attn.q_lora_rank is None or not attn.use_dsa):
        problems.append("not a DSA attention with q_lora")
    return problems


def _check_decode_branches(attn, view) -> None:
    """Any other configuration is a programming error (the draft step engages
    only on this one)."""
    problems = _decode_problems(view, attn)
    if problems:
        raise RuntimeError(
            "DraftAttention DECODE steps do not copy this configuration: "
            + "; ".join(problems)
        )


DRAFT_SPARSE_MLA_ENV = "SGLANG_NVIDIA_MEGAKERNEL_GLM_DRAFT_SPARSE_MLA"


def draft_sparse_mla_on() -> bool:
    """The draft layer's sparse MLA and value up-projection on the family's kernels
    (``SGLANG_NVIDIA_MEGAKERNEL_GLM_DRAFT_SPARSE_MLA=1``; default off: SGLang's)."""
    return os.environ.get(DRAFT_SPARSE_MLA_ENV, "0") == "1"


class DraftFusedAttention(FusedAttention, DraftAttention):
    """Draft attention with the MLA prologue on the family's kernel (and, opt-in, the
    sparse MLA and the value up-projection)."""

    # The draft rule: the indexer query stays stock in the draft layer
    index_q = AttentionStep.index_q

    def __init__(self, glue: AttentionGlue, rows: int) -> None:
        from sgl_nvidia_mega.glm5_3.runtime import SLOTS

        super().__init__(glue, rows)
        # qkv_a (per forward): the family's GEMM in the draft extend, else the
        # stock fused-A GEMM (+ the indexer key / head-gate projection)
        self._qa_extend, self.qa = self.qa, None
        # static per (mode, rows) and equal on every rank; opt-in (default off):
        # SGLANG_NVIDIA_MEGAKERNEL_GLM_DRAFT_SPARSE_MLA=1 (needs slot draft)
        self.fused_sparse = draft_sparse_mla_on() and "draft" in SLOTS

    def sparse_mla(self, attn, q_fp8: torch.Tensor, topk_indices, step):
        """The family's sparse MLA over the top-k cache rows when the ids are the
        kernel's layout (int32 ``[rows, top-k]``, contiguous, a static fact of the
        captured shape), else the stock call with the draft's cache lengths
        (``DraftAttention.sparse_mla_seq_lens``)."""
        if (
            self.fused_sparse
            and topk_indices is not None
            and topk_indices.dtype == torch.int32
            and topk_indices.dim() == 2
            and topk_indices.shape[1] == TOPK
            and topk_indices.shape[0] <= q_fp8.shape[0]
            and topk_indices.is_contiguous()
        ):
            return FusedAttention.sparse_mla(self, attn, q_fp8, topk_indices, step)
        return AttentionStep.sparse_mla(self, attn, q_fp8, topk_indices, step)

    def uv_proj(self, attn, attn_output: torch.Tensor) -> torch.Tensor:
        if self.fused_sparse:
            return FusedAttention.uv_proj(self, attn, attn_output)
        return AttentionStep.uv_proj(self, attn, attn_output)

    def runs_indexer(self, attn, step) -> bool:
        # The draft layer runs its own indexer in the forwards without a top-k
        # carry (DraftAttention.forward), although it is marked skip_topk.
        return bool(step.run_indexer)

    def qkv_a(self, attn, x, step) -> torch.Tensor:
        decode = step.forward_batch.forward_mode.is_decode()
        self.qa = None if decode else self._qa_extend
        return super().qkv_a(attn, x, step)


class DraftAttentionGlue(AttentionGlue):
    """The draft layer's packed attention weights (owned here), compiled forms
    and step groups per row count."""

    def __init__(self, nextn) -> None:
        self.derived = DerivedWeights()
        super().__init__(nextn, self.derived, layers=[nextn.model.decoder])

    def step_reasons(self, nextn, forward_batch, view) -> List[str]:
        """Host-only facts the draft prologue needs (read at the first capture of
        each draft graph; any reason on any rank keeps it stock)."""
        return super().step_reasons(nextn, forward_batch, view) + _decode_problems(view)

    def for_rows(self, rows: int) -> Optional[DraftAttention]:
        if f"prologue.{kernel_rows(rows)}" not in self.fn:
            return None
        return DraftFusedAttention(self, rows)


class PreparedInput(NamedTuple):
    """The draft layer's first input already through its input norm: ``norm`` (the
    attention input) and ``residual`` (the stream's written residual), as a fused sum +
    norm (the TP4 row-parallel eh_proj partials summed in the target's LL hop,
    ``ll.draft``) leaves them; the layer's attention prepare is then skipped."""

    norm: torch.Tensor
    residual: torch.Tensor


def select_rows(hidden_states: torch.Tensor, forward_batch, index: torch.Tensor):
    """Keep only the ``index`` rows of a prepared MLP input and of the residual its
    prepare wrote (slot draft_rowselect: the draft extend reads the layer output on
    the ``select_index`` rows only). Every later stage (the MLP, its sum, the final
    add + norm) is row-independent, so the kept rows hold what the full-row stream
    holds on them.

    The draft-extend gate (``draft_step.select_index_rows``) admits only layouts
    where the prepare leaves a plain tensor on every token of this rank beside a
    written residual on the same rows; anything else is a programming error and
    raises (on every rank alike: the layout is a static fact of the captured
    shape)."""
    from sglang.srt.layers.layer_boundary.residual.batch import stream_of

    stream = stream_of(forward_batch)
    residual = stream.residual
    num_tokens = forward_batch.input_ids.shape[0]
    if (
        not isinstance(hidden_states, torch.Tensor)
        or stream.pending is not None
        or not isinstance(residual, torch.Tensor)
        or hidden_states.shape[0] != num_tokens
        or residual.shape[0] != num_tokens
    ):
        raise RuntimeError(
            "NVIDIA megakernel: GLM-5.3 / GLM-5.2 draft: the draft-extend row select "
            f"needs the NextN MLP input as a plain tensor on all {num_tokens} rows "
            "beside a written residual on the same rows (got "
            f"{type(hidden_states).__name__}, pending {stream.pending is not None}, "
            f"residual {getattr(residual, 'shape', None)})"
        )
    stream.write(residual.index_select(0, index))
    return hidden_states.index_select(0, index)


def decoder_layer_forward(
    layer,
    attention: Optional[AttentionStep],
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch,
    zero_allocator,
    prev_topk_indices: Optional[torch.Tensor] = None,
    view=None,
    ffn_rows: Optional[torch.Tensor] = None,
    prepared: bool = False,
):
    """``DeepseekV2DecoderLayer.forward`` (main af856717) for the draft layer,
    with ``self.self_attn(...)`` replaced by the step group's ``forward`` and
    ``o_proj`` (``forward_absorb_core`` ends with ``self.o_proj``); ``view`` is
    the running forward's ForwardView. With ``attention`` None, SGLang's own
    ``self.self_attn(...)`` call. With ``ffn_rows`` (slot draft_rowselect), the
    MLP and everything after it run on those rows only (``select_rows``).
    ``prepared``: ``hidden_states`` is already the normalized attention input and the
    stream holds its written residual (``PreparedInput``), so the attention prepare is
    skipped; only with an ``attention`` step group, which sets the attention inputs
    itself. Returns ``(hidden_states, topk_indices)`` as the stock layer does."""
    if prepared and attention is None:
        # SGLang's self_attn reads the attention inputs that the skipped prepare sets
        raise RuntimeError(
            "NVIDIA megakernel: GLM-5.3 / GLM-5.2 draft: a prepared draft-layer input "
            "(the eh_proj sum with the input norm) needs a draft attention step "
            "group; SGLang's attention runs the layer's attention prepare"
        )
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.layers.layer_boundary.residual import access as residual_access
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    hidden_states_orig = residual_access.buffer(hidden_states)
    # The NextN forward passes no captured outputs, GEMM-output allocator or
    # next full-attention layer (its prefetch is then a no-op).
    if not prepared:
        hidden_states = layer.attn_boundary.prepare(
            hidden_states,
            forward_batch,
            capture_gathered=None,
            quant_format=layer._resolve_gfx95_quant_format(),
        )
    if attention is None:
        # SGLang's own attention (slot draft_rowselect at a width the draft
        # attention family does not serve); the NextN layer passes no llama-4
        # scaling, and decode context parallelism is refused
        with layer.self_attn.maybe_use_decode_attn_tp(forward_batch):
            hidden_states = layer.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                llama_4_scaling=None,
                input_on_attn_tp_slices=layer.attn_boundary.input_on_attn_tp_slices,
                prev_topk_indices=prev_topk_indices,
            )
        if isinstance(hidden_states, tuple):
            hidden_states, topk_indices = hidden_states
        else:
            topk_indices = None
    else:
        step = DraftStepContext(
            forward_batch=forward_batch,
            positions=positions,
            zero_allocator=zero_allocator,
            view=view,
        )
        # The step group enters the attention's decode-TP context itself and
        # clears the attention inputs; o_proj then runs in a second entry of that
        # context. Stock runs both in one entry and clears after o_proj.
        # Equivalent here: the context only acts with decode context parallelism
        # (refused), and o_proj reads no attention input.
        o_input, topk_indices = attention.forward(
            layer, hidden_states, prev_topk_indices, step
        )
        with layer.self_attn.maybe_use_decode_attn_tp(forward_batch):
            hidden_states, _ = layer.self_attn.o_proj(o_input)
    get_attn_tp_context().clear_attn_inputs()

    hidden_states = layer.attn_boundary.finish(hidden_states, forward_batch)
    hidden_states = layer.ffn_boundary.prepare(hidden_states, forward_batch)
    if ffn_rows is not None:
        # The attention above wrote every row's KV and indexer key; only the rows
        # the draft's LM head reads go on.
        hidden_states = select_rows(hidden_states, forward_batch, ffn_rows)

    if (
        isinstance(layer.mlp, DeepseekV2MoE)
        and not layer.mlp.experts.moe_runner_config.inplace
        and not torch.compiler.is_compiling()
        and isinstance(hidden_states_orig, torch.Tensor)
    ):
        from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

        mlp_ctx = moe_output_buffer_ctx(hidden_states_orig)
    else:
        mlp_ctx = nullcontext()

    with layer.ffn_boundary.exit(forward_batch) as ffn_exit, mlp_ctx:
        hidden_states = layer.mlp(hidden_states, forward_batch, None)
    hidden_states = ffn_exit.finish(hidden_states)
    return hidden_states, topk_indices
