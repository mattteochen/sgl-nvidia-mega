# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GPU checks of the K3.1 one-stream sparse verify schedule (dsa/verify.py PreparedSparseVerifyMla.run):
the late-wait MLA query (sm103/k3/mla/query.py ``late_wait``) and the paged top-k that releases its PDL dependents at
entry (SGLang topk_transform_paged_v2(trigger_at_entry=True)), on one stream with the split sparse core behind them.

Needs one SM100-family GPU; skipped on the CPU runner.

Gates (fixed before any run, never loosened):
- test_late_query_bitwise (rows 1, 2, 5, 8): the late-wait MLA query's FP8 query rows and the KV-cache bytes it
  inserts are BITWISE equal to the default MLA query's on the same inputs; bytes outside the inserted slots unchanged.
- test_one_stream_chain (eager x3, then a captured graph replayed x3): on one stream, a scoring stand-in that spins
  100 us and then writes the scores AND the in-projection rows (it releases its dependents only at exit, as DeepGEMM's
  paged logits do), the top-k releasing at entry, the late-wait MLA query, the split core. Before every run the
  selection, the query, the inserted cache slots, the in-projection rows, the scores and the core's partials are stale
  or poisoned. After it: the query and the cache bytes BITWISE equal to the reference (sequential, synchronised),
  every row's selected slot set equal to the reference's, and the core's partials / stats BITWISE equal to a
  synchronised rerun of the core on the chain's own selection and query (so the core read final inputs).

Mutation to apply by hand (must fail this file):
- query.py ``exit_sync``: drop its ``griddepcontrol_wait()``: test_one_stream_chain (the late query can complete
  before the top-k, so the core may read a stale selection).
Not covered: a predecessor of the top-k that releases its dependents before its own inputs are complete; the schedule
excludes it by construction (dsa/verify.py LOGITS_RELEASE_AT_EXIT).
"""

from __future__ import annotations

import math

import pytest
import torch

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU",
)

HEADS, TOPK, PAGE = 6, 2048, 64
PITCH = 3040  # the QF in-projection pitch
BMM1, BMM2 = 192.0**-0.5, 0.75
PAGES = 2048  # 131072 slots
SPIN_NS = 100_000


def _bf16(g, *shape, scale=1.0):
    return (torch.randn(shape, generator=g, device="cuda") * scale).to(torch.bfloat16)


class Weights:
    """The MLA query's weights in dsa/verify.py's argument order: qnorm, kvnorm, Q_B, W_UK_T, W_UV, q / k scale inverses."""

    def __init__(self, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.qnorm = (1 + 0.1 * torch.randn(1536, generator=g, device="cuda")).to(
            torch.bfloat16
        )
        self.kvnorm = (1 + 0.1 * torch.randn(512, generator=g, device="cuda")).to(
            torch.bfloat16
        )
        self.qb = _bf16(g, HEADS * 192, 1536, scale=1 / math.sqrt(1536))
        self.uk = _bf16(g, HEADS, 128, 512, scale=1 / math.sqrt(128))
        uv = _bf16(g, HEADS, 128, 512, scale=5 / math.sqrt(512))
        self.uv = uv.transpose(1, 2)  # [6, 512, 128], latent axis contiguous
        self.qinv = torch.tensor([1 / 0.05], device="cuda")
        self.kinv = torch.tensor([1 / 0.04], device="cuda")

    def all(self):
        return self.qnorm, self.kvnorm, self.qb, self.uk, self.uv, self.qinv, self.kinv


def _query_kernel(rows, weights, cache, late):
    from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import layout
    from sgl_nvidia_mega.kimi_k31.sm103.k3.mla.prepared import compile_query
    from sgl_nvidia_mega.kimi_k31.sm103.k3.mla.query import MlaQuery

    specs = tuple(layout(w) for w in (*weights.all(), cache))
    device = torch.cuda.current_device()
    return compile_query(
        rows, HEADS, PITCH, specs, device, 0, MlaQuery, (), late_wait=late
    )


def _launch_query(kernel, weights, projected, cache, slots, query):
    import cutlass

    from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import stream, to_cute

    views = [to_cute(w, 4 if w.dtype == torch.float32 else 16) for w in weights.all()]
    qnorm, kvnorm, qb, uk, _, qinv, kinv = views
    kernel(
        to_cute(projected[:, :2112]),
        qnorm,
        kvnorm,
        qb,
        uk,
        to_cute(cache),
        to_cute(slots, 8),
        qinv,
        kinv,
        cutlass.Float32(1e-6),
        to_cute(query),
        stream(torch.cuda.current_device()),
    )


def _inputs(rows, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    projected = _bf16(g, rows, PITCH)
    cache = torch.randint(
        0, 256, (PAGES, PAGE, 576), generator=g, device="cuda", dtype=torch.int32
    ).to(torch.uint8)
    slots = torch.randperm(PAGES * PAGE, generator=g, device="cuda")[:rows].to(
        torch.int64
    )
    if rows > 2:
        slots[1] = -1  # a padded row inserts nothing
    return projected, cache, slots


@needs_gpu
@pytest.mark.parametrize("rows", (1, 2, 5, 8))
def test_late_query_bitwise(rows):
    weights = Weights(11 + rows)
    projected, cache0, slots = _inputs(rows, 100 + rows)
    outs = []
    for late in (False, True):
        cache = cache0.clone()
        query = torch.full((rows, HEADS, 576), 0xFF, dtype=torch.uint8, device="cuda")
        _launch_query(
            _query_kernel(rows, weights, cache, late),
            weights,
            projected,
            cache,
            slots,
            query,
        )
        torch.cuda.synchronize()
        outs.append((query, cache))
    (q0, c0), (q1, c1) = outs
    assert torch.equal(q0, q1), "late-wait query rows differ from the default query's"
    assert torch.equal(c0, c1), (
        "late-wait cache inserts differ from the default query's"
    )
    touched = torch.zeros(PAGES * PAGE, dtype=torch.bool, device="cuda")
    touched[slots[slots >= 0]] = True
    keep = ~touched.view(PAGES, PAGE)
    assert torch.equal(c1[keep], cache0[keep]), (
        "bytes outside the inserted slots changed"
    )
    assert not torch.equal(c1[~keep], cache0[~keep]) or bool((slots < 0).all()), (
        "nothing inserted"
    )


def _late_writer_kernel():
    """Spins, then copies the scores and the in-projection rows. No gdc_launch_dependents: its PDL dependents launch
    only as its CTAs exit, as DeepGEMM's SM100 paged logits (no explicit trigger)."""
    import triton
    import triton.language as tl

    @triton.jit
    def late_writer(
        S_SRC, S_DST, NS, P_SRC, P_DST, NP, BLOCK: tl.constexpr, spin_ns: tl.constexpr
    ):
        t0 = tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
        )
        t = t0
        while t - t0 < spin_ns:
            t = tl.inline_asm_elementwise(
                "mov.u64 $0, %globaltimer;",
                "=l",
                [],
                dtype=tl.int64,
                is_pure=False,
                pack=1,
            )
        for start in range(tl.program_id(0) * BLOCK, NS, tl.num_programs(0) * BLOCK):
            i = start + tl.arange(0, BLOCK)
            tl.store(S_DST + i, tl.load(S_SRC + i, i < NS), i < NS)
        for start in range(tl.program_id(0) * BLOCK, NP, tl.num_programs(0) * BLOCK):
            i = start + tl.arange(0, BLOCK)
            tl.store(P_DST + i, tl.load(P_SRC + i, i < NP), i < NP)

    return late_writer


@needs_gpu
def test_one_stream_chain():
    from sglang.kernels.ops.attention.dsv4.topk import (
        plan_topk_v2,
        topk_transform_paged_v2,
    )

    from sgl_nvidia_mega.kimi_k31.dsa.sparse_mla6 import SparseMla6

    rows = 8
    weights = Weights(7)
    final_projected, cache0, slots = _inputs(rows, 77)
    g = torch.Generator(device="cuda").manual_seed(78)
    lengths = (120_000 + torch.arange(rows, device="cuda")).to(
        torch.int32
    )  # causal lengths, all > top-k
    width = PAGES * PAGE
    final_scores = torch.randn((rows, width), generator=g, device="cuda")
    table = (
        torch.randperm(PAGES, generator=g, device="cuda")
        .to(torch.int32)[None]
        .expand(rows, PAGES)
    )
    plan = plan_topk_v2(lengths)
    torch.cuda.synchronize()  # the plan comes a forward earlier in production
    late_query = _query_kernel(rows, weights, cache0, True)
    device = torch.device("cuda", torch.cuda.current_device())
    core = SparseMla6(device, rows, heads=HEADS)

    projected = torch.zeros_like(final_projected)
    scores = torch.zeros_like(final_scores)
    cache = cache0.clone()
    query = torch.empty((rows, HEADS, 576), dtype=torch.uint8, device="cuda")
    selected = torch.empty((rows, TOPK), dtype=torch.int32, device="cuda")

    # Reference: the same steps, synchronised, from the final inputs.
    ref_cache, ref_query = cache0.clone(), torch.empty_like(query)
    _launch_query(
        _query_kernel(rows, weights, cache0, False),
        weights,
        final_projected,
        ref_cache,
        slots,
        ref_query,
    )
    ref_selected = torch.empty_like(selected)
    topk_transform_paged_v2(final_scores, lengths, table, ref_selected, PAGE, plan)
    torch.cuda.synchronize()
    ref_sets = ref_selected.sort(dim=1).values
    writer = _late_writer_kernel()

    def chain():
        projected.zero_()  # stale in-projection rows
        scores.zero_()  # stale scores (all ties)
        cache.copy_(cache0)
        query.fill_(0xFF)
        selected.fill_(-1)
        core.partial.fill_(float("nan"))
        core.stats.fill_(float("nan"))
        ns, np_ = final_scores.numel(), final_projected.numel()
        writer[(64,)](
            final_scores.view(-1),
            scores.view(-1),
            ns,
            final_projected.view(-1),
            projected.view(-1),
            np_,
            BLOCK=1024,
            spin_ns=SPIN_NS,
        )
        topk_transform_paged_v2(
            scores, lengths, table, selected, PAGE, plan, trigger_at_entry=True
        )
        _launch_query(late_query, weights, projected, cache, slots, query)
        core.run(query, cache, selected, lengths, (BMM1, BMM2))

    def check(what):
        torch.cuda.synchronize()
        assert torch.equal(query, ref_query), (
            f"{what}: query rows differ (the late query read stale rows)"
        )
        assert torch.equal(cache, ref_cache), f"{what}: cache inserts differ"
        assert torch.equal(selected.sort(dim=1).values, ref_sets), (
            f"{what}: selected slot sets differ"
        )
        got = core.partial.clone(), core.stats.clone()
        core.run(query, cache, selected, lengths, (BMM1, BMM2))
        torch.cuda.synchronize()
        assert torch.equal(got[0].view(torch.uint8), core.partial.view(torch.uint8)), (
            f"{what}: partials (stale input)"
        )
        assert torch.equal(got[1].view(torch.uint8), core.stats.view(torch.uint8)), (
            f"{what}: stats (stale input)"
        )

    for attempt in range(3):
        chain()
        check(f"eager {attempt}")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        chain()
    for attempt in range(3):
        graph.replay()
        check(f"replay {attempt}")
