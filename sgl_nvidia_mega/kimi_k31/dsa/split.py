# SPDX-License-Identifier: Apache-2.0
"""Context-split DSA verify indexer, local side.

Each of the ``world`` TP ranks scores the logical pages ``16 j + rank`` of every request (page-strided
over the replicated index-K cache) and takes its exact local top-``width`` as merge candidates, ``width``
the merge's candidate count (not 2048): (FP32 score bits, global logical position), ``(0, -1)`` padded,
ties by position ascending, so the set is exact against a deterministic single-rank top-2048's order. The
16-rank merge turns them into the KV slots the sparse core reads; when a rank's candidates cannot certify the
threshold, the merge's rescue rereads that rank's local scores (kept unmodified until the next layer).

A row with causal length ``c`` owns a prefix of its local positions: every owned page below ``c // 64``
is full, so ``L(c) = 64 * full + (c % 64 if page 16 * full + rank == c // 64 else 0)``.
"""

from functools import cache

import torch

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/ops/attention/dsa/paged_mqa_logits.py": ("_restore_row_stride",),
    "kernels/ops/attention/dsv4/topk.py": ("topk_transform_paged_candidates_v2",),
    "srt/layers/attention/dsa/dsa_dcp_sharded.py": ("DcpTopKMerge",),
}

PAGE, PAGE_BITS, TOPK = 64, 6, 2048
# Context guard: split a forward only when its longest causal length reaches this. Below it the replicated path is
# faster: the split's local logits, local top-k and merge are a fixed cost per layer, while the replicated indexer's
# cost grows with the context; on the GB300 TP16 verify step the two cross at about this length.
SPLIT_MIN = 250000
# Candidates per rank in the split merge (its own symmetric buffer; SGLang's day-0 DCP merge sizes its own). With
# 64-token page striding a row's top keys cluster on few ranks: on real AgentX rows (5 DSA layers, 96-160K) the
# largest per-rank share of the global top-2048 reached p99 232 / max 239 (fair share 128), so 192 would leave the
# certificate to the rescue on ~25 % of rows and 256 on none of them; the merge's fallback counters in the step
# watch the margin.
SPLIT_CAND_K = 256
# Rows longer than this run the clustered candidate top-k (one block per row below it).
CLUSTER_FLOOR = 16384
# The clustered top-k's coarse bin width: a row whose threshold bin overflows the 2048-entry tie buffer is redone
# exactly on one block; 12 bits narrow the bin 4x against 10, so far fewer real rows take that slow path (exact
# either way).
COARSE_BITS = 12


def overflow_rows(device):
    """int32 [1]: local rows whose clustered top-k overflowed its tie buffer and was redone exact, this run."""
    index = (
        torch.device("cuda", device).index if isinstance(device, int) else device.index
    )
    return _overflow_rows(torch.cuda.current_device() if index is None else index)


@cache
def _overflow_rows(index):
    return torch.zeros(1, dtype=torch.int32, device=torch.device("cuda", index))


def local_length(lengths, rank, world):
    """Owned local prefix of causal ``lengths`` (int32) on ``rank``: 64 per full stripe of ``world`` pages plus the
    rank's share of the last stripe, the page formula above in 6 elementwise launches."""
    stripe = PAGE * world
    tail = torch.clamp(lengths % stripe - PAGE * rank, min=0, max=PAGE)
    return (lengths // stripe * PAGE + tail).to(torch.int32)


class LocalIndexer:
    """One per device, shared by every DSA layer of the verify graph. ``prepare`` runs once per forward (on the
    index stream at forward start, else the first layer's call); ``run`` per layer returns the [rows, width, 2]
    candidates."""

    def __init__(self, device, *, requests, query_width, max_pages, world, rank, width):
        self.world, self.rank, self.q = world, rank, query_width
        rows = requests * query_width
        self.local_pages = -(-max_pages // world)
        self.global_page = torch.arange(self.local_pages, device=device) * world + rank
        self.local_table = torch.zeros(
            requests, self.local_pages, dtype=torch.int32, device=device
        )
        # [local contexts; local causal lengths], computed in one pass
        self.local_both = torch.zeros(2, rows, dtype=torch.int32, device=device)
        self.local_contexts = self.local_both[0].view(requests, query_width)
        self.local_lengths = self.local_both[1]
        self.candidates = torch.empty(rows, width, 2, dtype=torch.int32, device=device)
        self.overflow_rows = overflow_rows(device)
        self.schedule = None
        self.scores = (
            None  # the last layer's local scores (the merge's rescue reads them)
        )
        self.prepared_for = None
        # The prepare's completion on its stream; a one-stream step joins it once per forward (``join``).
        self.prepared = torch.cuda.Event()
        self.joined_for = None

    def prepare(self, table, step):
        """The forward's local subtable, local context / causal lengths and the DeepGEMM schedule over them.
        Pages past the table repeat its last column; they lie beyond every local length, never read."""
        import deep_gemm

        torch.index_select(
            table,
            1,
            self.global_page.clamp(max=table.shape[1] - 1),
            out=self.local_table,
        )
        both = torch.stack((step.score_contexts.reshape(-1), step.causal_lengths))
        self.local_both.copy_(local_length(both, self.rank, self.world))
        # the SM count fp8_paged_mqa_logits runs on, as stock's resolve_num_sms
        self.schedule = deep_gemm.get_paged_mqa_logits_metadata(
            self.local_contexts, PAGE, deep_gemm.get_num_sms()
        )
        self.prepared.record()
        self.prepared_for = step
        self.joined_for = None

    def join(self, step, stream):
        """Order ``stream`` after this forward's prepare, once per forward: the one-stream schedule scores on main,
        while the prepare ran on the index stream at forward start (overlapping the KDA layers). Without a prepare
        for ``step`` yet, ``run`` prepares inline on the scoring stream and nothing needs joining."""
        if self.prepared_for is step and self.joined_for is not step:
            stream.wait_event(self.prepared)
            self.joined_for = step

    def run(self, query, gates, cache, table, step, scored=None):
        """``scored``: an event recorded once the local scoring is enqueued, before the candidate top-k."""
        import deep_gemm
        from sglang.kernels.ops.attention.dsa.paged_mqa_logits import (
            _restore_row_stride,
        )

        if self.prepared_for is not step:
            self.prepare(table, step)
            self.joined_for = step  # prepared on this stream
        scores = deep_gemm.fp8_paged_mqa_logits(
            query.view(step.batch_requests, step.query_width, 32, 128),
            cache.view(-1, PAGE, 1, 132),
            gates.squeeze(-1),
            self.local_contexts,
            self.local_table,
            self.schedule,
            self.local_pages * PAGE,
            clean_logits=False,
        )
        self.scores = _restore_row_stride(scores)
        if scored is not None:
            scored.record()
        return self.select(self.scores)

    def select(self, scores):
        """This rank's candidates from its local ``scores`` [rows, >= local length] FP32 under
        ``local_lengths``: the exact local top-``width`` set (ties by position ascending), as global
        positions. ``scores`` stays unmodified (windows start at 0: no head mask), for the rescue."""
        from sglang.kernels.ops.attention.dsv4.topk import (
            topk_transform_paged_candidates_v2,
        )

        topk_transform_paged_candidates_v2(
            scores,
            self.local_lengths,
            out_candidates=self.candidates,
            world=self.world,
            rank=self.rank,
            deterministic=True,
            cluster_floor=CLUSTER_FLOOR,
            page_bits=PAGE_BITS,
            overflow_rows=self.overflow_rows,
            coarse_bits=COARSE_BITS,
        )
        return self.candidates


class SplitMerge:
    """The 16-rank DCP top-k merge in split mode, shared by the layers: from every rank's candidates, each rank
    writes the row's whole global top-2048 as KV slots (stable ties: score desc, position asc)."""

    def __init__(self, group, max_rows):
        from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import DcpTopKMerge

        # SGLang's factory sizes world * cand_k + TOPK per row slot; the split slot also holds every candidate's
        # translated slot (one word per entry), so the allocation's cand_k is twice the merge's
        self.merge = DcpTopKMerge.create(
            group, max_rows, TOPK, group.rank_in_group, cand_k=2 * SPLIT_CAND_K
        )
        self.cand_k = SPLIT_CAND_K if self.merge is not None else 0

    def usable(self, rows):
        return self.merge is not None and self.merge.usable(rows)

    def run(
        self, candidates, scores, causal_lengths, row_table, out, release_at_entry=False
    ):
        """``candidates``: [rows, cand_k, 2] this rank's local top-cand_k; ``scores``: its local FP32 scores
        [rows, >= local length] (the rescue reads them); ``row_table``: [rows, pages] logical page -> KV page
        of each row (row stride 0 allowed). ``release_at_entry``: the merge releases its PDL dependents right
        after its wait (the one-stream schedule's late MLA query)."""
        from ..sm103.dsa.split_merge import dcp_topk_merge

        if self.merge is None:
            raise RuntimeError("Context-split merge is unavailable")
        merge = self.merge
        dcp_topk_merge(
            candidates,
            scores,
            causal_lengths,
            row_table,
            buffer=merge.buffer,
            multicast_ptr=merge.multicast_ptr,
            peer_ptrs=merge.peer_ptrs,
            counters=merge.counters,
            union_scratch=merge.union_scratch,
            out_slots=out,
            out_fallback=merge.fallback[: out.shape[0]],
            rank=merge.dcp_rank,
            span=PAGE,
            cand_k=self.cand_k,
            split=True,
            release_at_entry=release_at_entry,
        )
        return out
