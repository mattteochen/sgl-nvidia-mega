# SPDX-License-Identifier: Apache-2.0
"""Causal sparse DSA extension of the tensor-only TARGET_VERIFY entry.

The existing executor, KDA rings, MoE, projection and aux consumers are reused.
Index-K is written for all query rows before scoring. Native paged MQA matches
stock's [1,Q,H,D] score layout; per-row causal lengths mask top-k selection.
"""

import logging
from dataclasses import dataclass
from functools import cache

import cutlass
import sglang.srt.layers.attention.dsa.dsa_dcp_sharded as DCP_SHARDED
import torch
from cutlass.cute.runtime import make_fake_stream
from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
    is_one_nvlink_clique,
)
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    all_gather_inner,
    create_state,
)
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.runtime_context import get_parallel

from sgl_nvidia_mega.common.cute_cache import cached_compile, compile_factory
from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import fake, layout, stream, to_cute
from sgl_nvidia_mega.kimi_k31.sm103.k3.mla.value import MlaValue, MlaValueFold

from ..k3.projection_storage import mla_pitch
from ..projection_storage import qf_columns
from ..verify_binding import VerifyStepView
from ..verify_contract import served_request_batches, verify_keys
from ..verify_spec import BuiltK31Verify
from .indexer import IndexProjection, IndexWeights
from .mla import _CP_MAX_ROWS, CpSparseMla, SparseMla
from .scratch import RowScratch, row_buffer
from .sparse_mla6 import TOPK as CORE_TOPK
from .sparse_mla6 import SparseMla6

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "srt/distributed/device_communicators/custom_all_reduce_utils.py": (
        "is_one_nvlink_clique",
    ),
    "srt/distributed/device_communicators/triton_symm_mem_ag.py": (
        "all_gather_inner",
        "create_state",
    ),
    "srt/distributed/parallel_state.py": (
        "in_the_same_node_as",
        "get_tp_group",
    ),
    "srt/runtime_context.py": ("get_parallel",),
    "kernels/ops/attention/dsa/paged_mqa_logits.py": ("_restore_row_stride",),
    "kernels/ops/attention/dsv4/topk.py": ("topk_transform_paged_v2",),
    "srt/layers/attention/dsa/dsa_dcp_sharded.py": (
        "dcp_global_topk",
        "dcp_localize_compact",
        "_TOPK_MERGE",
    ),
    "srt/layers/dcp/comm.py": ("dcp_a2a_lse_reduce",),
    "kernels/ops/kvcache/dsa_fused_store_index_cache.py": (
        "fused_store_index_k_cache",
    ),
}

logger = logging.getLogger(__name__)


@cache
def _index_stream(device):
    return torch.cuda.Stream(device=device)


@cache
def _gate_stream(device):
    """The stock chain's head-gate GEMM stream of the non-QF sparse steps (QF off: the host packed no indexer rows,
    see _enable_qf)."""
    return torch.cuda.Stream(device=device)


@cache
def _direct_query_state(group, device):
    """One stable buffer of the DCP core's query rows (CpSparseMla: up to _CP_MAX_ROWS rows of
    128 heads) for serial DCP sparse layers and graph profiles, or None (the query is
    all-gathered on the group) where the group is not one NVLink clique with multicast.

    The entry barrier stays enabled on every gather: a rank cannot overwrite the
    previous layer's query until all ranks have finished consuming it on main.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "the direct DCP query gather must initialize before graph capture"
        )
    if not all(in_the_same_node_as(group.cpu_group)) and not is_one_nvlink_clique(
        group.cpu_group, group.device
    ):
        logger.info(
            "NVIDIA megakernel: the DCP group is not one NVLink clique; the query is "
            "all-gathered on the group"
        )
        return None
    state = create_state(
        group.device_group,
        group.rank_in_group,
        _CP_MAX_ROWS,
        128 * 576 // 2,
        device=device,
    )
    # Raw FP8 bytes are transported as bf16-sized words, without conversion. The
    # padding heads past DCP x heads must stay zero, including on the first replay.
    state.comm_buff.zero_()
    torch.cuda.synchronize(device)
    # Also the barrier: no rank writes into a peer's buffer before the peer zeroed it. The
    # ranks agree on multicast, or they would gather on different paths.
    multicast = torch.tensor([int(state.symm_mem_hdl.multicast_ptr != 0)])
    torch.distributed.all_reduce(
        multicast, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    if not multicast.item():
        logger.info(
            "NVIDIA megakernel: the DCP group has no multicast; the query is all-gathered "
            "on the group"
        )
        return None
    return state


@cache
@compile_factory
def _padded_value(rows, heads, pitch, weight_layout, device, q, latent_heads=16):
    """Read the real heads directly from the sparse core's ``latent_heads``-head output
    (16: the padded DCP1 core; ``heads``: the merged DCP rows). MlaValue releases its PDL
    dependent (the o-proj) at entry, so the o-proj's whole weight preload overlaps the core
    (bitwise: the o-proj still waits for MlaValue's grid)."""
    latent = fake((rows, heads, 512), (latent_heads * 512, 512, 1))
    weight = fake(*weight_layout)
    gate = fake((rows, heads * 128), (pitch, 1))
    lengths = fake((rows // q,), (1,), torch.int32, 4)
    output = fake((rows, heads * 128))
    with torch.accelerator.device_index(device):
        return cached_compile(
            MlaValue(heads, rows, q, early_trigger=True),
            latent,
            weight,
            gate,
            lengths,
            output,
            make_fake_stream(),
        )


@cache
@compile_factory
def _fold_value(rows, heads, pitch, weight_layout, device, q, splits):
    """MlaValueFold over the split sparse core's partials (SparseMla6): the split merge, W_UV and the gate in one
    kernel, which releases its PDL dependent (the o-proj) right after its own wait, behind a release fence (value.py).
    ``splits`` (the core's split count, from its tokens per split) is part of the compile key."""
    partial = fake((rows, splits, heads, 512), None, torch.float32, 16)
    stats = fake((rows, splits, heads, 2), None, torch.float32, 8)
    weight = fake(*weight_layout)
    gate = fake((rows, heads * 128), (pitch, 1))
    lengths = fake((rows // q,), (1,), torch.int32, 4)
    output = fake((rows, heads * 128))
    with torch.accelerator.device_index(device):
        return cached_compile(
            MlaValueFold(heads, rows, q, splits),
            partial,
            stats,
            weight,
            gate,
            lengths,
            cutlass.Float32(1.0),
            output,
            make_fake_stream(),
        )


@dataclass(frozen=True)
class SparseVerifyStep(VerifyStepView):
    causal_lengths: torch.Tensor = None
    score_contexts: torch.Tensor = None
    score_schedule: torch.Tensor = None
    topk_plan: torch.Tensor = None
    sparse: int = 0
    # Decode context parallel (index-K and latent KV token-strided: global position p on
    # rank p % dcp_size at local p // dcp_size). ``local_contexts``: int32[Breq, Q] keys
    # this rank holds per row (the native score's contexts); ``local_slots``: int64[rows]
    # this rank's latent slot per written token, -1 where another rank owns it.
    dcp_size: int = 1
    dcp_rank: int = 0
    local_contexts: torch.Tensor = None
    local_slots: torch.Tensor = None
    # Context-split indexer for this forward: set by the host from the longest causal length
    # (dsa.split.SPLIT_MIN), uniform across ranks, a separate graph variant.
    split: int = 0

    def validate(self, *, auxiliary_width=None):
        super().validate(auxiliary_width=auxiliary_width)
        keys = verify_keys(self.query_width, served_request_batches(self.query_width))
        if (self.batch_requests, self.query_width, self.row_count) not in keys:
            raise ValueError("sparse verify requires a supported request/query key")
        if self.sparse:
            if self.causal_lengths.shape != (self.row_count,):
                raise ValueError("sparse verify needs one causal length per query")
            if self.score_contexts.shape != (self.batch_requests, self.query_width):
                raise ValueError(
                    "sparse verify native score needs int32[Breq,Q] contexts"
                )
            if (
                self.causal_lengths.dtype != torch.int32
                or self.score_contexts.dtype != torch.int32
            ):
                raise ValueError("sparse verify causal lengths/contexts must be int32")
            if self.score_schedule is None or self.topk_plan is None:
                raise ValueError("sparse verify requires current schedule/top-k plan")
            if self.dcp_size > 1:
                if (
                    self.local_contexts is None
                    or self.local_contexts.shape
                    != (self.batch_requests, self.query_width)
                    or self.local_contexts.dtype != torch.int32
                ):
                    raise ValueError(
                        "DCP sparse verify needs int32[Breq,Q] local contexts"
                    )
                if self.local_slots is None or self.local_slots.shape != (
                    self.row_count,
                ):
                    raise ValueError("DCP sparse verify needs one local slot per row")
                if self.split:
                    raise ValueError(
                        "the context-split indexer needs the replicated index-K cache (no DCP)"
                    )
        elif self.split:
            raise ValueError("the context-split indexer runs only in sparse verify")


# DCP sparse verify whose top-k merge is the custom one-shot kernel (dsa_dcp_sharded._TOPK_MERGE usable for the
# rows): the query all-gather and its copies run on the main stream right after the MLA query, overlapping the
# indexer chain on the index stream, instead of on the index stream after the selection. Every rank orders its DCP
# collectives the same way: the selection's cross-rank merge waits for the gather's event. Otherwise (no usable
# merge: a NCCL candidate gather on the index stream) the gather follows the selection.
_EARLY_QAG_LOGGED = []
# DeepGEMM builds whose SM100 paged MQA logits release their PDL dependents only at exit (no launch_dependents in
# deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh; checked for 0.2.9). The one-stream sparse schedule's late
# MLA query relies on it (PreparedSparseVerifyMla.one_stream); add a version only after checking its kernel.
LOGITS_RELEASE_AT_EXIT = ("0.2.9",)
_ONE_STREAM_LOGGED = []
_PREFETCH_LOGGED = []
_DIRECT_QAG_LOGGED = []
_QF_STOCK_CHAIN_LOGGED = []


def dcp_layout():
    """(DCP size, rank) of the attention group: the index-K writers keep a token only on
    its owning rank (slot % size == rank, at row slot // size)."""
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    try:
        return parallel.attn_dcp_size, parallel.attn_dcp_rank
    except (
        RuntimeError,
        ValueError,
    ):  # no parallel config published (model-free tests): no DCP
        return 1, 0


def dcp_store_args():
    """The index-K store's trailing (dcp_size, dcp_rank) under DCP; none without it, so the
    DCP1 call stays the stock one."""
    size, rank = dcp_layout()
    return (size, rank) if size > 1 else ()


def store_index_k(key, cache, slots, norm):
    """Stock's index-K write from the BF16 rows ``key`` [rows, 128] (any row stride): flashinfer
    LayerNorm, then fused_store_index_k_cache (DCP-mapped). ``norm`` = (FP32 weight, bias, eps)."""
    from flashinfer.norm import layernorm
    from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
        fused_store_index_k_cache,
    )

    weight, bias, eps = norm
    # LayerNorm supports a padded row stride; its output is contiguous, so the store needs no copy.
    fused_store_index_k_cache(
        layernorm(key, weight, bias, eps), cache, slots, 64, *dcp_store_args()
    )


class VerifySelection:
    """Verify top-k: stock topk_transform_paged_v2 (the stock target-verify method, deterministic=False,
    over the stock per-row plan), so the MK matches stock, also on tie-heavy rows where topk_v2 is inexact.
    ``topk``: the slots selected per row (the model's index top-k)."""

    def __init__(self, device, rows, split=None, *, topk, scratch=None):
        self.rows, self.topk = rows, topk
        self.selected = row_buffer(
            scratch, "selection.selected", rows, (topk,), torch.int32, device
        )
        self.row_tables = {}
        # (dsa.split.LocalIndexer, 16-rank merge), shared by the layers; None keeps the replicated selection
        self.split = split

    def row_table(self, table, q):
        """Stock top-k's per-row page table: row r reads request r // q."""
        b, pages = table.shape
        if b == 1:
            return table.expand(q, pages)  # row stride 0: no copy
        rows = self.row_tables.get(pages)
        if rows is None:
            rows = self.row_tables[pages] = table.new_empty((b * q, pages))
        rows.view(b, q, pages).copy_(table.unsqueeze(1).expand(b, q, pages))
        return rows

    def run(
        self,
        query,
        gates,
        cache,
        table,
        step,
        collective_after=None,
        scored=None,
        release_at_entry=False,
    ):
        """``collective_after``: DCP only, an event the cross-rank selection waits for after the scoring is enqueued
        (the early query all-gather on main), so every rank issues its DCP collectives in the same order.
        ``scored``: an event recorded on this stream once the scoring (paged logits) is enqueued, before the top-k.
        ``release_at_entry``: the replicated top-k releases its PDL dependents at entry (the one-stream schedule's
        late MLA query); its dependents still wait for the whole top-k before reading what it writes."""
        import deep_gemm
        from sglang.kernels.ops.attention.dsa.paged_mqa_logits import (
            _restore_row_stride,
        )

        if self.split is not None and step.split:
            local, merge = self.split
            candidates = local.run(query, gates, cache, table, step, scored=scored)
            return merge.run(
                candidates,
                local.scores,
                step.causal_lengths,
                self.row_table(table, step.query_width),
                self.selected,
                release_at_entry=release_at_entry,
            )

        contexts = step.score_contexts if step.dcp_size == 1 else step.local_contexts
        score_fn = deep_gemm.fp8_paged_mqa_logits
        scores = score_fn(
            query.view(step.batch_requests, step.query_width, 32, 128),
            cache.view(-1, 64, 1, 132),
            gates.squeeze(-1),
            contexts,
            table,
            step.score_schedule,
            table.shape[1] * 64,
            clean_logits=False,
        )
        scores = _restore_row_stride(scores)
        if scored is not None:
            scored.record()
        if step.dcp_size > 1:
            if collective_after is not None:
                torch.cuda.current_stream(scores.device).wait_event(collective_after)
            return self.select_dcp(scores, table, step)
        # Native scoring computes through the last row's context (same as stock).
        # Top-k masks each row to P+j+1; no future key can become a selected slot.
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2

        topk_transform_paged_v2(
            scores,
            step.causal_lengths,
            self.row_table(table, step.query_width),
            self.selected,
            64,
            step.topk_plan,
            deterministic=False,
            trigger_at_entry=release_at_entry,
        )
        return self.selected

    def select_dcp(self, scores, table, step):
        """Stock DCP selection: each rank's top-k candidates over its own keys, merged
        across the group to the global top-k (``deterministic=True``, as stock DCP), then
        this rank's slots compacted to the front: (local rows [rows, top-k], counts).
        The host owns the collective and its workspace."""
        from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
            dcp_global_topk,
            dcp_localize_compact,
        )

        slots = dcp_global_topk(
            scores,
            step.local_contexts.view(-1),
            step.causal_lengths,
            self.row_table(table, step.query_width),
            self.topk,
            64,
            step.topk_plan,
        )
        return dcp_localize_compact(slots)


@cache
def _split_scratch(device, max_rows):
    """The split core's partials and stats, shared by every MLA layer of the device (and both builds of an in-boot
    A/B; one graph replays at a time): about 19 MB per rank (one buffer per split count, at the widest profile).

    Invariant (a write-after-read): layer L's fold (MlaValueFold, the last reader) completes before layer L + 1's
    core (SparseMla6) writes them. The core writes only after its own griddepcontrol.wait, which returns once its
    prerequisite grids completed, so it suffices that each kernel on main between the two forwards the fold's
    completion: it is launched without PDL (it starts after its predecessor completed), or it executes
    griddepcontrol.wait in at least one CTA on every launch (it cannot complete before its predecessor). The side
    streams (index, MoE shared expert, aux, weight prefetch) only add event edges into main; main's own chain is
    the path that carries the order. Audited: every kernel
    on that chain waits, except the MoE routing kernel (moe/front.py RouteSitu, polled) above 8 rows, which never
    waits; there the order is carried by data instead: its routing CTAs poll the router logits that the front GEMM
    (WsGemm / Fp32FrontGemm, or the merged shared kernel) publishes only after its own wait, whose predecessor (the
    o-proj, then the fold) has completed. That includes this rank's own shard: the route role polls all experts'
    logits from this rank's mailbox row (moe/front.py, ``poll`` on ``mailbox`` at column 3584 / 7168 + 8 tid), and
    every rank, this one included, writes its shard there only through the front GEMM's multicast store
    (gemm/ws_gemm.py publish, ``multicast_words`` to ``mc``), which runs after that GEMM's griddepcontrol.wait;
    there is no local path to the logits, so the poll cannot finish on the remote shards alone. Recheck the audit when a kernel on main between two MLA layers drops its
    wait or a no-wait kernel stops depending on data published after a wait."""
    return RowScratch(device, max_rows)


class PreparedSparseVerifyMla:
    def __init__(
        self,
        base,
        weights,
        rows,
        max_context,
        split=None,
        *,
        index_topk,
        scratch=None,
        padded_core=False,
    ):
        """``index_topk``: the model's index top-k (keys selected per row). ``split``: the context-split indexer,
        built only for the split indexer's own top-k (BuiltSparseVerify._build_split)."""
        self.base = base
        # Up to 8 rows the index query is decode's one-kernel FusedIndexQuery (same rounding points, head gate from
        # the layer input); it is built for 1-8 rows (sm103/dsa/index_q.py), wider steps run the stock chain.
        self.fused_index = rows <= 8
        if self.fused_index:
            from ..sm103.dsa.index_q import FusedIndexQuery

            self.index_projection = FusedIndexQuery(weights, rows)
        else:
            self.index_projection = IndexProjection(weights, rows, scratch=scratch)
        # The fused index query reads only the in-projection (and, without QF, the layer input), not the index-K
        # writer, so it runs on main right after the in-projection instead of queueing behind the writer on the index
        # stream (NV #192 INDEX_Q_OFF_WRITER mode 2). The stock chain (several launches) stays on the index stream.
        self.index_q_on_main = self.fused_index
        self.hidden = None  # the layer input; set by the index-K writer for the non-QF fused query
        # Query front (QF, NV #229): (index-K column, head-gate column, (LayerNorm weight, bias, eps)) when the
        # in-projection also computes the indexer's wk / weights_proj rows; set by BuiltSparseVerify (_enable_qf).
        # The index query then reads the gate from the projection and stores this step's index-K rows itself.
        self.qf = None
        self.selection = VerifySelection(
            base.device, rows, split=split, topk=index_topk, scratch=scratch
        )
        self.dcp_size, self.dcp_rank = dcp_layout()
        # One-stream sparse schedule: in-projection -> index query -> paged logits -> top-k -> MLA query
        # (late_wait) -> core -> value, all on main, with no fork, join or event: the top-k releases its PDL
        # dependents at entry, so the MLA query still co-runs with the selection (not with the logits: the MLA query
        # launches behind the top-k, which launches behind the logits' exit). Needs the index query on main and QF
        # (checked at run time: QF is set after the build) and DCP1 (under DCP the query gathers across the ranks
        # before its dependents may start). A context-split step runs it too: local logits -> local candidates
        # -> the 16-rank merge, which is PDL-launched, waits before it reads anything and releases at entry.
        # Ported from vLLM's DCP1 "late_front" order (vllm-project/vllm f4c96184b890 and main 8c5ffad660f8,
        # vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/overlap.py, Apache-2.0): select -> late MLA query
        # -> core on one stream. vLLM's select releases right after its wait; SGLang's paged top-k here releases at
        # entry, equally safe because the logits before it release only at exit (LOGITS_RELEASE_AT_EXIT).
        self.one_stream_off = self._one_stream_off()
        # The DCP1 sparse core. The split core (SparseMla6 + MlaValueFold: the real heads, split-K FP32 partials merged
        # inside the W_UV / gate kernel, no padded query copy) runs wherever its layout applies:
        # - at most 8 heads per rank: the core puts the heads on the n = 8 side of one MMA tile (TP16: 6; TP8's 12 do
        #   not fit);
        # - DCP1: under DCP each rank holds 1/D of the selected keys and the core is CpSparseMla, whose rows merge
        #   across the ranks by LSE;
        # - the index top-k is the core's compiled one (sparse_mla6 TOPK, kTopK in the kernel): it checks the
        #   selection's width at launch.
        # Elsewhere, and when ``padded_core`` is requested (tests of that path), trtllm-gen's 16-head
        # core runs behind the padded query copy, then MlaValue. The two cores are not bitwise equal (P FP16 vs E4M3,
        # FP32 vs BF16 partials, summation order: sparse_mla6.py). ``padded_reason`` names every cause of the
        # fallback; BuiltSparseVerify logs it with the core.
        # The padded core (SparseMla + _padded_value) stays for > 8 heads per rank (TP8) and another index top-k;
        # under DCP the sparse steps run CpSparseMla.
        reasons = []
        if padded_core:
            reasons.append("the padded core was requested")
        if base.heads > 8:
            reasons.append(
                f"{base.heads} heads per rank > 8 (the split core's MMA n = 8)"
            )
        if self.dcp_size > 1:
            reasons.append(f"DCP{self.dcp_size} (the core is CpSparseMla)")
        # Defensive: spec.py refuses index_topk != 2048 at admission today, so this cause is unreachable; it keeps
        # the split core's compiled top-k explicit if that refusal is lifted.
        if index_topk != CORE_TOPK:
            reasons.append(
                f"index top-k {index_topk} != the split core's compiled {CORE_TOPK}"
            )
        self.padded_reason = "; ".join(reasons) or None
        self.split_core = not reasons
        self.mla = self.mla6 = None
        if self.split_core:
            self.mla6 = SparseMla6(
                base.device,
                rows,
                heads=base.heads,
                scratch=_split_scratch(
                    base.device, rows if scratch is None else scratch.max_rows
                ),
            )
        else:
            self.mla = SparseMla(
                base.device,
                max_context,
                rows,
                heads=base.heads,
                top_k=index_topk,
                scratch=scratch,
            )
        self.index_stream = _index_stream(base.device)
        self.gate_stream = _gate_stream(base.device)
        self.packed_index_gate = False
        self._q_gathered = (
            torch.cuda.Event()
        )  # the early query all-gather (and its copies) done
        self._scored = (
            torch.cuda.Event()
        )  # the paged logits enqueued (the MLA query runs after them)
        self.sparse_values = {}
        self.late_queries = {}
        self.index_cache = None
        self.step = None
        # DCP: every rank's core runs all TP x heads over the keys it owns, then the rows
        # LSE-merge back to their head owners (built when the attention group is DCP).
        self.cp_mla = None
        self.direct_qag = None
        if self.dcp_size > 1:
            self.cp_mla = CpSparseMla(
                base.device,
                max_context,
                rows,
                heads=self.dcp_size * base.heads,
                top_k=index_topk,
                scratch=scratch,
            )
            # Each rank multicasts its FP8 heads straight into the core's query rows; CpSparseMla
            # bounds the heads and rows to the buffer's.
            self.direct_qag = _direct_query_state(get_parallel().dcp_group, base.device)
            if self.direct_qag is not None:
                # Bind the full padded buffer before capture, not the 96-head
                # slice returned by all_gather_inner. No copy or rebind at run time.
                self.cp_mla.query = (
                    self.direct_qag.comm_buff[:rows]
                    .view(torch.float8_e4m3fn)
                    .view(
                        rows,
                        1,
                        128,
                        576,
                    )
                )
        self.cp_values = {}
        self.cp_latent = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def latent(self):
        if self.step is not None and self.step.sparse:
            if self.step.dcp_size > 1:
                return self.cp_latent
            if self.split_core:  # MlaValueFold merges the latent in its registers; no BF16 latent is stored
                return None
            return self.mla.output[:, 0, : self.base.heads]
        return self.base.latent

    def _log_one_stream(self, rows, split=False):
        key = "split" if split else "replicated"
        if (
            key not in _ONE_STREAM_LOGGED
        ):  # use-time line (capture or eager), once per process and kind
            _ONE_STREAM_LOGGED.append(key)
            if split:
                logger.info(
                    "NVIDIA megakernel: one-stream split verify engaged (rows=%d): index query -> local paged logits "
                    "-> local candidates -> 16-rank merge (releases at entry) -> MLA query (late wait) -> core on "
                    "main, no index-stream fork/join",
                    rows,
                )
            else:
                logger.info(
                    "NVIDIA megakernel: one-stream sparse verify engaged (rows=%d): index query -> paged logits -> "
                    "top-k (releases at entry) -> MLA query (late wait) -> core on main, no index-stream fork/join",
                    rows,
                )

    def _one_stream_off(self):
        """Why the one-stream sparse schedule cannot apply to this build (None when it can)."""
        if not self.index_q_on_main:
            return "the index query is not on main (more than 8 rows)"
        if self.dcp_size > 1:
            return f"DCP{self.dcp_size}"
        import deep_gemm

        version = getattr(deep_gemm, "__version__", None)
        if version not in LOGITS_RELEASE_AT_EXIT:
            return f"deep_gemm {version}: paged logits release point not checked (LOGITS_RELEASE_AT_EXIT)"
        return None

    def prepare_cache(self, cache, *, prepare_base=True):
        if prepare_base:
            self.base.prepare_cache(cache)
        for rows, q in self.base.kernels:
            if rows != self.selection.rows:
                continue
            if self.one_stream_off is None:
                self.late_queries[rows, q] = self.base.late_query(rows)
            if self.split_core:
                self.sparse_values[rows, q] = _fold_value(
                    rows,
                    self.base.heads,
                    self.base.pitches[rows],
                    layout(self.base.weights[4]),
                    self.base.device.index,
                    q,
                    self.mla6.splits,
                )
            else:
                self.sparse_values[rows, q] = _padded_value(
                    rows,
                    self.base.heads,
                    self.base.pitches[rows],
                    layout(self.base.weights[4]),
                    self.base.device.index,
                    q,
                )
            if self.cp_mla is not None:  # the merged rows hold this rank's heads only
                self.cp_values[rows, q] = _padded_value(
                    rows,
                    self.base.heads,
                    self.base.pitches[rows],
                    layout(self.base.weights[4]),
                    self.base.device.index,
                    q,
                    latent_heads=self.base.heads,
                )
        return self

    def early_gather(self, rows):
        """The selection's merge is the one-shot kernel for ``rows`` (no NCCL on the index stream that could run
        concurrently with a gather on main)."""
        merge = DCP_SHARDED._TOPK_MERGE
        if merge is None or not merge.usable(rows):
            return False
        if not _EARLY_QAG_LOGGED:  # use-time, once per process
            _EARLY_QAG_LOGGED.append(True)
            logger.info(
                "NVIDIA megakernel: early query gather engaged (DCP sparse verify gathers the query on the "
                "main stream after the MLA query; the selection merge waits for it)"
            )
        return True

    def gather_query(self, query, rows):
        """This rank's FP8 query rows [rows, heads x 576] all-gathered along the rows into
        the DCP core's [rows, DCP x heads, 576] (rank-major heads, the merge's order)."""
        heads = self.dcp_size * self.base.heads
        if self.direct_qag is not None:
            all_gather_inner(
                self.direct_qag,
                query.view(torch.bfloat16).view(rows, self.base.heads * 576 // 2),
                tp_hidden_dim=heads * 576 // 2,
                skip_entry_sync=False,
                safe=False,
            )
            if not _DIRECT_QAG_LOGGED:
                _DIRECT_QAG_LOGGED.append(True)
                logger.info(
                    "NVIDIA megakernel: direct query gather engaged (DCP%d FP8 query multicast "
                    "into the 128-head layout; entry and exit barriers retained)",
                    self.dcp_size,
                )
            return
        own = query.view(torch.uint8).view(rows, self.base.heads * 576)
        gathered = get_parallel().dcp_group.all_gather(own, dim=-1)
        self.cp_mla.query.view(torch.uint8)[:, 0, :heads].copy_(
            gathered.view(rows, heads, 576)
        )

    def merge_heads(self, out, lse):
        """Each head owner's rows from every rank's partials (stock a2a LSE reduce, base-2)."""
        from sglang.srt.layers.dcp.comm import dcp_a2a_lse_reduce
        from sglang.srt.runtime_context import get_parallel

        heads = self.dcp_size * self.base.heads
        parallel = get_parallel()
        # The server's --dcp-comm-backend, as stock MLA: fi_a2a's MNNVL workspace is
        # allocated before capture only when that backend is selected.
        return dcp_a2a_lse_reduce(
            out[:, 0, :heads],
            lse[:, :heads],
            parallel.dcp_group,
            is_lse_base_on_e=False,
            comm_backend=parallel.dcp_comm_backend,
        )

    def prepare_gate(self, hidden):
        if self.step is not None and self.step.sparse and not self.fused_index:
            self.index_projection.prepare_gate(hidden)

    def index_query(self, projected, slots, prefetch=None):
        """(FP8 index query [rows, 32, 128], FP32 head weights [rows, 32, 1]) of this step's rows. Under QF it also
        stores the rows' index-K (global write ``slots``, DCP-mapped like stock's store) from the in-projection's
        columns: inside the fused kernel at 1-8 rows (index_q.cuh kQF: the kernel's one-warp-per-row layout serves
        up to 8 rows), otherwise LayerNorm + the stock store after the stock chain, on the same stream.
        ``prefetch``: (page table, score contexts) of the replicated paged logits that follow; the fused kQF kernel
        pulls those index-K pages into L2 after its PDL wait."""
        if self.qf is None:
            if self.fused_index:
                return self.index_projection.run(self.hidden, projected)
            return self.index_projection.project_query(projected)
        key_col, gate_col, norm = self.qf
        if self.fused_index:
            return self.index_projection.run_qf(
                projected,
                key_col,
                gate_col,
                slots,
                self.index_cache,
                norm,
                (self.dcp_size, self.dcp_rank),
                prefetch=prefetch,
            )
        # The stock chain reads the gate at projected[:, gate_col:] (_enable_qf sets it).
        if (
            not _QF_STOCK_CHAIN_LOGGED
        ):  # use-time line (capture or eager), once per process
            _QF_STOCK_CHAIN_LOGGED.append(True)
            logger.info(
                "NVIDIA megakernel: QF stock chain engaged (rows=%d > 8): head gate from projection columns "
                "%d-%d, index-K LayerNorm + store from columns %d-%d on the index stream",
                projected.shape[0],
                gate_col,
                gate_col + 32,
                key_col,
                key_col + 128,
            )
        result = self.index_projection.project_query(projected)
        store_index_k(
            projected[:, key_col : key_col + 128], self.index_cache, slots, norm
        )
        return result

    def run(
        self, projected, out, *, cache, slots, block_table, lengths, totals=None, q=1
    ):
        step = self.step
        if step is None or not step.sparse:
            dense = lambda: self.base.run(  # noqa: E731
                projected,
                out,
                cache=cache,
                slots=slots,
                block_table=block_table,
                lengths=lengths,
                totals=totals,
                q=q,
            )
            if step is None or self.qf is None:
                return dense()
            # QF, dense step (short context): the in-projection computed this step's index-K rows too; LayerNorm and
            # store them on the index stream beside the dense MLA (only later sparse steps read them) instead of the
            # writer's own GEMM on the layer input, and join before the layer ends.
            key_col, _, norm = self.qf
            main = torch.cuda.current_stream(projected.device)
            self.index_stream.wait_stream(main)
            with torch.cuda.stream(self.index_stream):
                store_index_k(
                    projected[:, key_col : key_col + 128], self.index_cache, slots, norm
                )
            result = dense()
            main.wait_stream(self.index_stream)
            return result
        b = self.base
        rows = projected.shape[0]
        mq, _, query, _ = b.kernels[rows, q]
        qnorm, kvnorm, qb, uk, uv, qinv, kinv = b.views
        dcp = step.dcp_size > 1
        if dcp and step.dcp_size != self.dcp_size:
            raise RuntimeError(
                f"DCP sparse verify built for {self.dcp_size} ranks, step has {step.dcp_size}"
            )
        # Under DCP the latent row of a written token lives on its owning rank only.
        write_slots = step.local_slots if dcp else slots
        args = (
            to_cute(projected[:, :2112]),
            qnorm,
            kvnorm,
            qb,
            uk,
            to_cute(cache.view(torch.uint8)),
            to_cute(write_slots, 8),
            qinv,
            kinv,
            b.eps,
            query,
        )
        s = stream(b.device)
        main = torch.cuda.current_stream(b.device)
        split_step = self.selection.split is not None and step.split
        if (
            self.index_q_on_main
        ):  # on main, right after the in-projection and ahead of the MLA query
            # The replicated logits read every index-K page of the context from HBM; index_q pulls them into
            # L2 first (not under DCP or a split step: those score only this rank's pages).
            prefetch = None if dcp or split_step else (block_table, step.score_contexts)
            if (
                prefetch is not None
                and self.qf is not None
                and self.fused_index
                and not _PREFETCH_LOGGED
            ):
                _PREFETCH_LOGGED.append(
                    True
                )  # use-time line (capture or eager), once per process
                logger.info(
                    "NVIDIA megakernel: sparse verify index-K L2 prefetch in index_q engaged (rows=%d)",
                    rows,
                )
            iq, gates = self.index_query(projected, slots, prefetch)
        if self.one_stream_off is None and self.qf is not None:
            self._log_one_stream(rows, split_step)
            if split_step:  # the forward's split prepare ran on the index stream: join it once per forward
                self.selection.split[0].join(step, main)
            # One stream (see __init__): the index query stored this step's index-K rows above, in main's order.
            # A split step: local logits -> local candidates -> 16-rank merge (releases at entry after its wait).
            selected = self.selection.run(
                iq, gates, self.index_cache, block_table, step, release_at_entry=True
            )
            self.late_queries[rows, q](*args, *b.query_views, s)
            if (
                not self.split_core
            ):  # trtllm-gen's padded query copy (plain, as in the two-stream schedule)
                self.mla.prepare_query(b.query_scratch[:rows])
            return self.attend(
                projected, out, cache, selected, lengths, step, rows, q, s, main
            )
        # Wait only for the input projection (and the index query when it ran on main); the MLA query is independent
        # of it. Without QF the index-K writer already runs ahead on the index stream. Under QF this wait is what
        # orders the selection's logits after this step's index-K store: the fused index query stored the rows on
        # main before this point in main's program order (the stock chain stores them below, on the index stream).
        self.index_stream.wait_stream(main)
        # Without QF the gate stream writes the stock chain's gate, unless the packed writer does (on the index
        # stream); under QF the gate is a column block of the projection.
        if self.qf is None and not self.packed_index_gate:
            self.index_stream.wait_stream(self.gate_stream)
        # Once the index query no longer waits for the writer, the paged logits start while the MLA query would still
        # hold SMs that the logits' one-CTA-per-SM schedule needs; the MLA query then waits for the logits to be
        # enqueued and runs beside the top-k (Rubin: -2.92 us per layer with the index query off the writer). Without
        # DCP only: under DCP the selection waits for the MLA query through the query gather, so delaying it would put
        # it on the chain.
        after_scoring = self.index_q_on_main and not dcp
        if not after_scoring:
            mq(*args, *b.query_views, s)
        early = dcp and self.early_gather(rows)
        if early:  # main: right behind the MLA query it gathers; overlaps the indexer chain below
            self.gather_query(b.query_scratch[:rows], rows)
            self._q_gathered.record()
        with torch.cuda.stream(self.index_stream):
            if not self.index_q_on_main:
                # Not run_copy: copying the MLA query would order MlaQuery before the indexer.
                iq, gates = self.index_query(projected, slots)
            selected = self.selection.run(
                iq,
                gates,
                self.index_cache,
                block_table,
                step,
                collective_after=self._q_gathered if early else None,
                scored=self._scored if after_scoring else None,
            )
            if dcp and not early:
                # After the selection's candidate gather on this stream: one DCP-group
                # collective at a time (no concurrent NCCL fallbacks on the group).
                self.index_stream.wait_stream(main)
                self.gather_query(b.query_scratch[:rows], rows)
        if after_scoring:  # behind the logits' enqueue; still ahead of the sparse core in main's program order
            main.wait_event(self._scored)
            mq(*args, *b.query_views, s)
        if not dcp and not self.split_core:
            # Copy before joining the indexer, so this independent work overlaps it. Keep this plain (non-PDL) copy
            # wherever trtllm-gen runs: trtllm-gen reads its per-row counts before its PDL wait, and the copy hides
            # that. The split core reads nothing before its wait and needs no copy.
            self.mla.prepare_query(b.query_scratch[:rows])
        main.wait_stream(self.index_stream)
        return self.attend(
            projected, out, cache, selected, lengths, step, rows, q, s, main
        )

    def attend(self, projected, out, cache, selected, lengths, step, rows, q, s, main):
        """The sparse core and the value kernel, on main, behind the selection and the MLA query."""
        b = self.base
        uv = b.views[4]  # W_UV (qnorm, kvnorm, qb, uk, uv, qinv, kinv)
        dcp = step.dcp_size > 1
        gate = to_cute(projected[:, 2112 : 2112 + b.heads * 128])
        if self.split_core:
            # Main is the fold's stream (``s``): the core -> fold PDL edge needs one stream (SparseMla6.run checks it).
            partial, stats = self.mla6.run(
                b.query_scratch[:rows],
                cache,
                selected,
                step.causal_lengths,
                b.stock_scales,
                stream=main.cuda_stream,
            )
            self.sparse_values[rows, q](
                to_cute(partial, 16),
                to_cute(stats, 8),
                uv,
                gate,
                to_cute(lengths, 4),
                cutlass.Float32(b.stock_scales[1]),
                to_cute(out),
                s,
            )
            return out
        if dcp:
            local_rows, counts = selected
            partial, lse = self.cp_mla.run_core(
                cache, local_rows, counts, b.stock_scales
            )
            self.cp_latent = latent = self.merge_heads(partial, lse)
            value = self.cp_values[rows, q]
        else:
            self.mla.run_core(cache, selected, step.causal_lengths, b.stock_scales)
            latent = self.mla.output[:, 0, : b.heads]
            value = self.sparse_values[rows, q]
        value(to_cute(latent), uv, gate, to_cute(lengths, 4), to_cute(out), s)
        return out


class SparseVerifyIndexKey:
    def __init__(self, base, core):
        self.base, self.core = base, core
        self.packed_weight = None
        # Under QF the core stores the sparse steps' index-K rows from the in-projection: no writer GEMM here.
        # The non-QF sparse writer below (packed writer GEMM, ``packed_index_gate``, the gate stream) runs when the
        # host packed no indexer rows (QF off). The dense steps' writer (``base.run``) stays.
        if core.qf is None and core.selection.rows == 8:
            # Preparation only. Both outputs retain the stock BF16 GEMM rounding.
            self.packed_weight = torch.cat(
                (base.weights.projection, core.index_projection.weights.gate), dim=0
            )
            self.projected = torch.empty(
                (8, 160), device=self.packed_weight.device, dtype=torch.bfloat16
            )
            if (
                not core.fused_index
            ):  # the fused query computes its gate from the layer input
                core.index_projection.gate = self.projected[:, 128:160]
            core.packed_index_gate = True

    def bind(self, cache, page_size, rows=(8,)):
        self.core.index_cache = cache
        return self.base.bind(cache, page_size, rows)

    def run(self, hidden, slots):
        if self.core.step is not None and self.core.qf is not None:
            # QF: the core stores this step's index-K rows from the in-projection (sparse steps in index_query, dense
            # steps beside the dense MLA in PreparedSparseVerifyMla.run); no GEMM on the layer input here.
            return
        if self.core.step is None or not self.core.step.sparse:
            return self.base.run(hidden, slots)
        side = self.core.index_stream
        gate = self.core.gate_stream
        main = torch.cuda.current_stream(hidden.device)
        side.wait_stream(main)
        # Read by the index query after the projection (on main for the fused query, else on the
        # index stream after its wait); the executor keeps ``hidden`` until the core has joined it.
        self.core.hidden = hidden
        if self.packed_weight is not None:
            from flashinfer.norm import layernorm
            from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
                fused_store_index_k_cache,
            )

            with torch.cuda.stream(side):
                torch.mm(hidden, self.packed_weight.T, out=self.projected)
                w = self.base.weights
                # LayerNorm supports this padded row stride; its output is
                # contiguous, so the stock cache writer needs no input copy.
                key = layernorm(self.projected[:, :128], w.norm, w.bias, w.eps)
                fused_store_index_k_cache(
                    key, self.base.cache, slots, 64, *dcp_store_args()
                )
            return
        gate.wait_stream(main)
        with torch.cuda.stream(side):
            self.base.run(hidden, slots)
        with torch.cuda.stream(gate):
            self.core.prepare_gate(hidden)


class MultiSparseVerifyMla:
    """One fixed scratch profile per row capacity; no step-time allocation. ``padded_core``: every profile builds
    the trtllm-gen 16-head core + MlaValue instead of the split core (PreparedSparseVerifyMla). ``index_topk``: the
    model's index top-k."""

    def __init__(
        self,
        base,
        weights,
        widths,
        max_context,
        split=None,
        padded_core=False,
        *,
        index_topk,
    ):
        self.base = base
        split = split or {}
        # The widths replay one at a time: one set of widest-width buffers serves them all.
        scratch = RowScratch(base.device, max(widths))
        self.profiles = {
            rows: PreparedSparseVerifyMla(
                base,
                weights,
                rows,
                max_context,
                split.get(rows),
                index_topk=index_topk,
                scratch=scratch,
                padded_core=padded_core,
            )
            for rows in widths
        }
        self.active = self.profiles[min(self.profiles)]

    def __getattr__(self, name):
        return getattr(self.active, name)

    @property
    def step(self):
        return self.active.step

    @step.setter
    def step(self, value):
        self.active = self.profiles[value.row_count]
        self.active.step = value

    def prepare_cache(self, cache):
        self.base.prepare_cache(cache)
        for profile in self.profiles.values():
            profile.prepare_cache(cache, prepare_base=False)
        return self

    def run(self, projected, *args, **kwargs):
        if projected.shape[0] != self.active.selection.rows:
            raise ValueError("sparse verify row capacity differs from the bound step")
        return self.active.run(projected, *args, **kwargs)


class MultiSparseVerifyIndexKey:
    def __init__(self, base, core):
        self.base, self.core = base, core
        self.writers = {
            rows: SparseVerifyIndexKey(base, profile)
            for rows, profile in core.profiles.items()
        }

    def bind(self, cache, page_size, rows=(8,)):
        for profile in self.core.profiles.values():
            profile.index_cache = cache
        return self.base.bind(cache, page_size, rows)

    def run(self, hidden, slots):
        return self.writers[hidden.shape[0]].run(hidden, slots)


def _enable_qf(core, key_weights):
    """The query front (QF, NV #229) on every profile of ``core`` when its packed in-projection carries the indexer
    rows [qkv-a | gate | wk | weights_proj] (the verify host packs them; projection_storage.qf_columns): (on, why
    off, None when on). The fused index query (1-8 rows) reads the gate column and stores index-K itself; the stock
    chain (wider rows) reads the gate columns and LayerNorms + stores index-K from the projection. A projection of
    [qkv-a | gate] only keeps the writer GEMM and the gate GEMM (QF off)."""
    heads = core.base.heads
    key_col, gate_col, pitch = qf_columns(heads)
    pitches = set(core.base.pitches.values())
    if pitches == {mla_pitch(heads)}:
        return False, "the host packed no indexer rows (wk | weights_proj) after them"
    if pitches != {pitch}:
        raise ValueError(
            f"sparse verify: MLA projection pitch {sorted(pitches)} at {heads} heads is neither "
            f"[qkv-a | gate] ({mla_pitch(heads)}) nor [qkv-a | gate | wk | weights_proj] ({pitch})"
        )
    norm = (key_weights.norm, key_weights.bias, key_weights.eps)
    for profile in core.profiles.values():
        profile.qf = (key_col, gate_col, norm)
        if not profile.fused_index:
            profile.index_projection.gate_col = gate_col
    return True, None


class BuiltSparseVerify(BuiltK31Verify):
    def __init__(self, weights, deadline_s):
        super().__init__(weights, deadline_s)
        self.sparse_cores = {}
        self._fused_logged = set()
        self._dcp_logged = set()
        self._core_logged = set()
        self.split = None  # rows -> (LocalIndexer, SplitMerge), shared by the layers
        self.split_device = None
        self.qf = False  # the query front (_enable_qf): one packed pitch, so every layer alike
        qf_off = None  # why QF is off (_enable_qf)
        for record in weights.layers:
            if record.attention_kind != 0:
                continue
            a, sc = record.attention, record.attention_scalars
            if len(a) != 12:
                raise ValueError("sparse verify needs index-Q/head-gate weight tensors")
            attention = self.resources.attention[record.layer_id]
            if self.split is None:
                self.split_device = attention.core.device
                self.split = self._build_split(
                    self.split_device, weights.context_length
                )
            core = MultiSparseVerifyMla(
                attention.core,
                IndexWeights(a[10], a[11], a[1], sc[0]),
                self.widths,
                weights.context_length,
                self.split,
                index_topk=self.index_topk,
            )
            attention.core = core
            self.sparse_cores[record.layer_id] = core
            # Before the writers: they skip their GEMM under QF.
            self.qf, qf_off = _enable_qf(core, self.indexers[record.layer_id].weights)
            self.indexers[record.layer_id] = MultiSparseVerifyIndexKey(
                self.indexers[record.layer_id], core
            )
        # One head count and one packed pitch on all 24 MLA layers.
        heads = next(iter(self.sparse_cores.values())).base.heads
        key_col, gate_col, pitch = qf_columns(heads)
        if self.qf:
            logger.info(
                "NVIDIA megakernel: sparse verify query front (QF) on: pitch %d, index-K col %d, head-gate col %d; "
                "1-8 rows store index-K in the fused index query, wider rows LayerNorm + store from the projection",
                pitch,
                key_col,
                gate_col,
            )
        else:
            logger.info(
                "NVIDIA megakernel: sparse verify query front (QF) off: the MLA projection is [qkv-a | gate] "
                "(pitch %d): %s; the index-K writer and the gate GEMM run",
                mla_pitch(heads),
                qf_off,
            )

    def _build_split(self, device, context_length):
        """The context-split indexer (a collective: every TP rank builds the merge's symmetric buffer), or {}
        (an empty split keeps every step on the replicated indexer): a context length below SPLIT_MIN, an index
        top-k other than the split's compiled TOPK, DCP (it scores the replicated index-K cache) or no usable
        16-rank merge. Every reason is rank-uniform."""
        from .split import SPLIT_MIN, TOPK, LocalIndexer, SplitMerge

        if context_length < SPLIT_MIN:  # no forward reaches it
            logger.info(
                "NVIDIA megakernel: sparse verify context split off: context length %d < %d",
                context_length,
                SPLIT_MIN,
            )
            return {}
        if (
            self.index_topk != TOPK
        ):  # its local top-k, candidates and merge are built for TOPK per row
            logger.info(
                "NVIDIA megakernel: sparse verify context split off: index top-k %d != the split indexer's %d",
                self.index_topk,
                TOPK,
            )
            return {}
        if dcp_layout()[0] > 1:
            logger.info(
                "NVIDIA megakernel: sparse verify context split off: DCP (it scores the replicated "
                "index-K cache)"
            )
            return {}
        from sglang.srt.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        merge = SplitMerge(group, max(self.widths))
        if not merge.usable(max(self.widths)):
            logger.info(
                "NVIDIA megakernel: sparse verify context split off: the 16-rank DCP top-k merge is "
                "unavailable (TP %d)",
                group.world_size,
            )
            return {}
        max_pages = -(-context_length // 64)
        logger.info(
            "NVIDIA megakernel: sparse verify context split armed: ctx >= %d, world %d, rows %s",
            SPLIT_MIN,
            group.world_size,
            self.widths,
        )
        return {
            rows: (
                LocalIndexer(
                    device,
                    requests=rows // self.query_width,
                    query_width=self.query_width,
                    max_pages=max_pages,
                    world=group.world_size,
                    rank=group.rank_in_group,
                    width=merge.cand_k,
                ),
                merge,
            )
            for rows in self.widths
        }

    def _prepare_split(self, view):
        """The split's once-per-forward prepare on the index stream at forward start: it overlaps the KDA layers
        before the first MLA layer instead of delaying that layer's selection. The cores then find it done
        (``prepared_for``); the executor hands them this same ``view.block_table``."""
        local = self.split[view.row_count][0]
        index_stream = _index_stream(self.split_device)
        index_stream.wait_stream(torch.cuda.current_stream(self.split_device))
        with torch.cuda.stream(index_stream):
            local.prepare(view.block_table, view)

    def summary(self):
        graphs = "dense/sparse/split" if self.split else "dense/sparse"
        return f"TARGET_VERIFY Breq={self.request_batches} Q={self.query_width}; causal sparse DSA; host {graphs} graphs"

    def run_verify(self, embeddings, view):
        if not isinstance(view, SparseVerifyStep):
            raise ValueError("sparse verify requires the host causal-metadata adapter")
        view.validate()
        for core in self.sparse_cores.values():
            core.step = view
        if view.split and self.split:
            self._prepare_split(view)
        result = super().run_verify(embeddings, view)
        key = (view.batch_requests, view.query_width)
        fused = view.sparse and any(
            c.active.fused_index for c in self.sparse_cores.values()
        )
        if fused and key not in self._fused_logged:  # engagement tag for A/B runs
            logger.info(
                "NVIDIA megakernel: sparse verify index query FusedIndexQuery%s Breq=%d Q=%d",
                " (QF: index-K stored in the kernel)" if self.qf else "",
                *key,
            )
            self._fused_logged.add(key)
        if view.sparse and view.dcp_size > 1 and key not in self._dcp_logged:
            logger.info(
                "NVIDIA megakernel: sparse verify under DCP%d (rank %d): CP sparse core + LSE merge Breq=%d Q=%d",
                view.dcp_size,
                view.dcp_rank,
                *key,
            )
            self._dcp_logged.add(key)
        if view.sparse and view.dcp_size == 1 and key not in self._core_logged:
            active = next(
                iter(self.sparse_cores.values())
            ).active  # one build on every layer
            if active.split_core:  # engagement tag for A/B runs
                logger.info(
                    "NVIDIA megakernel: sparse verify core: split MLA core (%d heads, %d tokens x %d splits) + "
                    "MlaValueFold, no padded query copy (not bitwise vs trtllm-gen) Breq=%d Q=%d",
                    active.mla6.heads,
                    active.mla6.tokens,
                    active.mla6.splits,
                    *key,
                )
            else:
                logger.info(
                    "NVIDIA megakernel: sparse verify core: trtllm-gen 16-head padded core + MlaValue (%s) "
                    "Breq=%d Q=%d",
                    active.padded_reason,
                    *key,
                )
            self._core_logged.add(key)
        return result


def build_from_tensors(weights, deadline_s):
    return BuiltSparseVerify(weights, deadline_s)
