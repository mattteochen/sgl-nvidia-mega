# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GPU checks of the K3.1 query-front index query (kimi_k31/sm103/dsa/index_q.cuh kQF, FusedIndexQuery.run_qf) on one
GPU: the head gate read from the input projection's BF16 columns, and the new tokens' index-K rows stored by the same
kernel, against the non-QF fused kernel, SGLang's writer (flashinfer layernorm + fused_store_index_k_cache) and an FP64
reference. Adapted from NV #229's test_k31_index_q_qf.py without its ue8m0 scale (ours keeps the exact amax / 448).
Needs one SM100-family GPU; skipped on the CPU runner.

Packed rows (TP16): [q_a | kv_a | gate (2112 + 768) | index-K (wk, 128) at 2880 | head gate (weights_proj, 32) at
3008], pitch 3040.

Gates, fixed before any run (never loosened):
- test_qf_query: FP8 query codes BITWISE equal to the non-QF fused kernel on the same q_a (that path is unchanged);
  head weights within 2^-7 relative of the non-QF kernel's (the gate is the same BF16 rounding point, another FP32
  summation order). The largest relative weight difference is printed.
- test_qf_index_k: every byte of the page pool outside the stored rows unchanged (poisoned pool); a negative slot
  stores nothing; stored rows vs SGLang's writer on a copy of the pool: FP8 codes within 1 step and <= 1 % of cells
  differing, FP32 scales within 2^-7 relative; the same against an FP64 LayerNorm reference with the stock
  quantizer; the writer vs that reference is printed as the control. Error bounds printed: max |dequant - FP64 key|
  relative to the row's amax, for QF and for the writer.
- test_qf_dcp_owner: dcp (4, r): a slot is stored only by rank r = slot % 4, at row slot // 4; nothing else changes.
- test_qf_prefetch: with the index-K page prefetch on (a 2,100-page pool, random page tables, contexts up to
  131,072 and past a page boundary, 1 or 2 requests), the FP8 query, the head weights and every byte of the pool are
  BITWISE equal to the same call without it (the prefetch only moves lines into L2), eager and in a CUDA graph.
"""

import math

import pytest
import torch

K_COL, G_COL, PITCH = 2880, 3008, 3040
PAGES = 6
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU",
)


def gen(seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return g


def index_weights(seed):
    from sgl_nvidia_mega.kimi_k31.dsa.indexer import IndexWeights

    g = gen(seed)
    rn = lambda *s: torch.randn(s, generator=g, device="cuda", dtype=torch.float32)  # noqa: E731
    bf = torch.bfloat16
    return IndexWeights(
        (rn(4096, 1536) / math.sqrt(1536)).to(bf),
        (rn(32, 7168) / math.sqrt(7168)).to(bf),
        (1 + 0.1 * rn(1536)).to(bf),
        1e-5,
    )


def key_norm(seed):
    g = gen(seed)
    gamma = 1 + 0.2 * torch.randn(128, generator=g, device="cuda")
    beta = 0.5 * torch.randn(128, generator=g, device="cuda")
    return gamma.float().contiguous(), beta.float().contiguous(), 1e-6


def run_qf(w, projected, slots, cache, norm, dcp=(1, 0), prefetch=None):
    from sgl_nvidia_mega.kimi_k31.sm103.dsa.index_q import FusedIndexQuery

    fused = FusedIndexQuery(w, projected.shape[0])
    fused.query.fill_(0xFF)
    fused.gates.fill_(float("nan"))
    q8, gates = fused.run_qf(
        projected, K_COL, G_COL, slots, cache, norm, dcp=dcp, prefetch=prefetch
    )
    torch.cuda.synchronize()
    return q8.view(torch.uint8).reshape(-1, 32, 128).clone(), gates.reshape(
        -1, 32
    ).clone()


def writer_store(projected, cache, slots, norm, dcp=()):
    from flashinfer.norm import layernorm
    from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
        fused_store_index_k_cache,
    )

    gamma, beta, eps = norm
    key = layernorm(projected[:, K_COL : K_COL + 128].contiguous(), gamma, beta, eps)
    fused_store_index_k_cache(key, cache, slots, 64, *dcp)
    torch.cuda.synchronize()


def ref_key(projected, norm):
    """FP64 LayerNorm (the exact key), and its BF16 rounding (the stored key's rounding point)."""
    gamma, beta, eps = norm
    x = projected[:, K_COL : K_COL + 128].double()
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    exact = (x - mean) / torch.sqrt(var + eps) * gamma.double() + beta.double()
    return exact, exact.to(torch.bfloat16).float()


def ref_store(projected, cache, slots, norm):
    """Stock's quantizer on the FP64 LayerNorm: scale = max(amax, 1e-4) / 448, codes of k * (1 / scale)."""
    _, k = ref_key(projected, norm)
    scale = torch.clamp(k.abs().amax(-1, keepdim=True), min=1e-4) / 448.0
    codes = (
        torch.clamp(k * (1.0 / scale), -448, 448)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    for r in range(projected.shape[0]):
        s = int(slots[r])
        if s < 0:
            continue
        page, off = s // 64, s % 64
        cache[page, off * 128 : off * 128 + 128] = codes[r]
        cache[page, 8192 + off * 4 : 8192 + off * 4 + 4] = (
            scale[r].float().view(torch.uint8)
        )


def rows_of(cache, slots):
    codes, scales = [], []
    for s in slots.tolist():
        if s < 0:
            continue
        page, off = s // 64, s % 64
        codes.append(cache[page, off * 128 : off * 128 + 128])
        scales.append(
            cache[page, 8192 + off * 4 : 8192 + off * 4 + 4].view(torch.float32)
        )
    return torch.stack(codes), torch.cat(scales)


def fp8_steps(a, b):
    """Per-cell distance in FP8 E4M3 steps (same-sign codes are ordered by their bit pattern)."""
    fa = a.view(torch.float8_e4m3fn).float()
    fb = b.view(torch.float8_e4m3fn).float()
    sa = torch.where(fa < 0, -(a.int() & 0x7F), a.int() & 0x7F)
    sb = torch.where(fb < 0, -(b.int() & 0x7F), b.int() & 0x7F)
    return (sa - sb).abs()


def compare(tag, codes, scales, rcodes, rscales):
    steps = fp8_steps(codes, rcodes)
    differ = float((steps > 0).float().mean())
    rel = float(((scales - rscales).abs() / rscales.abs()).max())
    print(
        f"{tag}: max steps {int(steps.max())}, cells differing {differ:.4%}, max scale rel {rel:.3e}",
        flush=True,
    )
    return int(steps.max()), differ, rel


def dequant_error(codes, scales, exact):
    deq = codes.view(torch.float8_e4m3fn).float() * scales[:, None]
    return float(((deq.double() - exact).abs().amax(-1) / exact.abs().amax(-1)).max())


@needs_gpu
@pytest.mark.parametrize("rows", (1, 3, 8))
@pytest.mark.parametrize("seed", (1, 2))
def test_qf_query(rows, seed):
    from sgl_nvidia_mega.kimi_k31.sm103.dsa.index_q import FusedIndexQuery

    w = index_weights(100 * seed + rows)
    g = gen(17 * seed + rows)
    projected = torch.randn((rows, PITCH), generator=g, device="cuda").to(
        torch.bfloat16
    )
    hidden = torch.randn((rows, 7168), generator=g, device="cuda").to(torch.bfloat16)
    # the in-projection's gate columns: the BF16 output of the same GEMM (stock's torch.mm rounding point)
    projected[:, G_COL : G_COL + 32] = torch.mm(hidden, w.gate.T)
    fused = FusedIndexQuery(w, rows)
    fq8, fgates = fused.run(hidden, projected)
    fq8 = fq8.view(torch.uint8).reshape(rows, 32, 128).clone()
    fgates = fgates.reshape(rows, 32).clone()
    slots = torch.full((rows,), -1, dtype=torch.int64, device="cuda")
    pool = torch.zeros((1, 64 * 132), dtype=torch.uint8, device="cuda")
    codes, weights = run_qf(w, projected, slots, pool, key_norm(2))
    assert torch.equal(codes, fq8), (
        "QF query codes != the non-QF fused kernel's on the same q_a"
    )
    rel = float(((weights - fgates).abs() / fgates.abs().clamp_min(1e-30)).max())
    print(
        f"qf_query rows {rows} seed {seed}: head weights max rel vs non-QF {rel:.3e}",
        flush=True,
    )
    assert rel <= 2.0**-7, f"head weights differ by {rel:.3e} relative"
    assert int(pool.sum()) == 0, "a negative slot was stored"


@needs_gpu
@pytest.mark.parametrize("rows", (1, 5, 8))
@pytest.mark.parametrize("seed", (1, 2))
def test_qf_index_k(rows, seed):
    w = index_weights(500 + 10 * seed + rows)
    g = gen(41 * seed + rows)
    projected = torch.randn((rows, PITCH), generator=g, device="cuda").to(
        torch.bfloat16
    )
    key = 0.5 + 2.0 * torch.randn(
        (rows, 128), generator=g, device="cuda"
    )  # nonzero mean
    projected[:, K_COL : K_COL + 128] = key.to(torch.bfloat16)
    norm = key_norm(7 * seed + rows)
    perm = torch.randperm(PAGES * 64, generator=g, device="cuda")[:rows].to(torch.int64)
    slots = perm.clone()
    if rows > 1:
        slots[rows // 2] = -1  # one negative slot: stores nothing
    poison = torch.randint(
        0, 256, (PAGES, 64 * 132), generator=g, device="cuda", dtype=torch.int32
    ).to(torch.uint8)
    pool, writer, ref = poison.clone(), poison.clone(), poison.clone()
    run_qf(w, projected, slots, pool, norm)
    writer_store(projected, writer, slots, norm)
    ref_store(projected, ref, slots, norm)
    # bytes outside the stored rows are unchanged
    touched = torch.zeros_like(pool, dtype=torch.bool)
    for s in slots.tolist():
        if s >= 0:
            touched[s // 64, (s % 64) * 128 : (s % 64) * 128 + 128] = True
            touched[s // 64, 8192 + (s % 64) * 4 : 8192 + (s % 64) * 4 + 4] = True
    assert torch.equal(pool[~touched], poison[~touched]), (
        "QF store changed bytes outside the stored rows"
    )
    qc, qs = rows_of(pool, slots)
    wc, ws = rows_of(writer, slots)
    rc, rs = rows_of(ref, slots)
    exact, _ = ref_key(projected[slots >= 0], norm)
    tag = f"rows {rows} seed {seed}"
    s1, d1, r1 = compare(f"qf_vs_writer {tag}", qc, qs, wc, ws)
    s2, d2, r2 = compare(f"qf_vs_fp64ref {tag}", qc, qs, rc, rs)
    compare(f"writer_vs_fp64ref (control) {tag}", wc, ws, rc, rs)
    print(
        f"dequant error vs FP64 key, relative to the row amax {tag}: "
        f"qf {dequant_error(qc, qs, exact):.3e}, writer {dequant_error(wc, ws, exact):.3e}",
        flush=True,
    )
    for steps, differ, rel in ((s1, d1, r1), (s2, d2, r2)):
        assert steps <= 1 and differ <= 0.01 and rel <= 2.0**-7, (steps, differ, rel)


@needs_gpu
@pytest.mark.parametrize("rank", (0, 1, 3))
def test_qf_dcp_owner(rank):
    rows, world = 8, 4
    w = index_weights(900 + rank)
    g = gen(77 + rank)
    projected = torch.randn((rows, PITCH), generator=g, device="cuda").to(
        torch.bfloat16
    )
    norm = key_norm(5)
    slots = torch.tensor(
        [3, 4, 9, 14, 21, 22, 27, 33], dtype=torch.int64, device="cuda"
    )
    poison = torch.randint(
        0, 256, (PAGES, 64 * 132), generator=g, device="cuda", dtype=torch.int32
    ).to(torch.uint8)
    pool, writer = poison.clone(), poison.clone()
    run_qf(w, projected, slots, pool, norm, dcp=(world, rank))
    writer_store(projected, writer, slots, norm, dcp=(world, rank))
    owned = torch.where(
        slots % world == rank, slots // world, torch.full_like(slots, -1)
    )
    touched = torch.zeros_like(pool, dtype=torch.bool)
    for s in owned.tolist():
        if s >= 0:
            touched[s // 64, (s % 64) * 128 : (s % 64) * 128 + 128] = True
            touched[s // 64, 8192 + (s % 64) * 4 : 8192 + (s % 64) * 4 + 4] = True
    assert torch.equal(pool[~touched], poison[~touched]), (
        "QF stored a slot this rank does not own"
    )
    if int((owned >= 0).sum()):
        qc, qs = rows_of(pool, owned)
        wc, ws = rows_of(writer, owned)
        steps, differ, rel = compare(f"qf_vs_writer dcp rank {rank}", qc, qs, wc, ws)
        assert steps <= 1 and differ <= 0.01 and rel <= 2.0**-7


@needs_gpu
@pytest.mark.parametrize("requests,q", ((1, 8), (2, 4)))
def test_qf_prefetch(requests, q):
    from sgl_nvidia_mega.kimi_k31.sm103.dsa.index_q import FusedIndexQuery

    rows, pages = requests * q, 2100
    w = index_weights(1300 + requests)
    g = gen(1400 + requests)
    projected = torch.randn((rows, PITCH), generator=g, device="cuda").to(
        torch.bfloat16
    )
    norm = key_norm(9)
    table = torch.stack(
        [
            torch.randperm(pages, generator=g, device="cuda")[:2049]
            for _ in range(requests)
        ]
    ).to(torch.int32)
    last = torch.tensor([131072, 70001][:requests], dtype=torch.int32, device="cuda")
    contexts = (
        last[:, None] - q + 1 + torch.arange(q, device="cuda", dtype=torch.int32)[None]
    ).contiguous()
    slots = (contexts.reshape(-1) - 1).to(
        torch.int64
    )  # the new tokens' own positions, inside the table
    slots = (
        table[torch.arange(rows, device="cuda") // q, slots // 64].to(torch.int64) * 64
        + slots % 64
    )
    poison = torch.randint(
        0, 256, (pages, 64 * 132), generator=g, device="cuda", dtype=torch.int32
    ).to(torch.uint8)
    base_pool, pf_pool = poison.clone(), poison.clone()
    base = run_qf(w, projected, slots, base_pool, norm)
    got = run_qf(w, projected, slots, pf_pool, norm, prefetch=(table, contexts))
    assert torch.equal(got[0], base[0]) and torch.equal(
        got[1].view(torch.int32), base[1].view(torch.int32)
    ), "prefetch changed the query or the head weights"
    assert torch.equal(pf_pool, base_pool), "prefetch changed the page pool"
    fused = FusedIndexQuery(w, rows)
    graph_pool = poison.clone()
    torch.cuda.synchronize()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        fused.run_qf(
            projected, K_COL, G_COL, slots, graph_pool, norm, prefetch=(table, contexts)
        )
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(fused.query.view(torch.uint8).reshape(-1, 32, 128), base[0]), (
        "graph: query differs"
    )
    assert torch.equal(graph_pool, base_pool), "graph: page pool differs"
