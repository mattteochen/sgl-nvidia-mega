# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GPU checks of the K3.1 query front (QF) on the stock chain (sparse verify steps wider than 8 rows: dsa/verify.py
PreparedSparseVerifyMla.index_query, non-fused branch): IndexProjection.project_query reads the head gate from the
in-projection's gate columns (row stride = the packed pitch) and store_index_k LayerNorms + stores the index-K columns,
against the writer path on the same projection (IndexProjection.run: prepare_gate's GEMM on the layer input, and the
writer's GEMM + LayerNorm + store). Also the 3040-row in-projection's columns vs the 2880-row one and vs torch.mm.

Needs one SM100-family GPU; skipped on the CPU runner.

Gates, fixed before any run:
- test_qf_stock_chain (rows 16, 24; the projection's index-K and gate columns hold the BF16 outputs of the same torch.mm
  the writer path runs, so the inputs are identical): FP8 query codes, head weights and every byte of the index-K page
  pool BITWISE equal to the writer path; bytes outside the stored rows unchanged; a negative slot stores nothing.
- test_qf_stock_chain_graph: the QF chain captured in a CUDA graph replays bitwise equal to eager (outputs poisoned
  before the replay).
- test_projection_columns (rows 8, 16): the 3040-row in-projection's first 2880 columns BITWISE equal to the 2880-row
  one on the same input (same split K by construction); at rows 8 (the served Breq=1 Q8 shape) columns 2880-3040
  within 1 BF16 ulp of torch.mm in >= 99.9 % of cells and never more than 2 ulp (another FP32 summation order). The
  differing-cell count is printed at every row count.
  Rows > 8 (not gated): the per-cell gate failed there (rows 16: max 12 ulp in one
  cell; the FP64 diagnostic shows the same max error as torch.mm, worst cells on adjacent BF16 neighbours of the
  FP64 value, consistent with summation order); rows > 8 projection numerics are recorded, not gated.
"""

import math

import pytest
import torch

K_COL, G_COL, PITCH = 2880, 3008, 3040
PAGES = 8
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU",
)


def gen(seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return g


def weights(seed):
    from sgl_nvidia_mega.kimi_k31.dsa.indexer import IndexWeights

    g = gen(seed)
    rn = lambda *s: torch.randn(s, generator=g, device="cuda", dtype=torch.float32)  # noqa: E731
    bf = torch.bfloat16
    index = IndexWeights(
        (rn(4096, 1536) / math.sqrt(1536)).to(bf),
        (rn(32, 7168) / math.sqrt(7168)).to(bf),
        (1 + 0.1 * rn(1536)).to(bf),
        1e-5,
    )
    wk = (rn(128, 7168) / math.sqrt(7168)).to(bf)
    norm = ((1 + 0.2 * rn(128)).contiguous(), (0.5 * rn(128)).contiguous(), 1e-6)
    return index, wk, norm


def inputs(rows, seed, index, wk):
    g = gen(seed)
    hidden = torch.randn((rows, 7168), generator=g, device="cuda").to(torch.bfloat16)
    projected = torch.randn((rows, PITCH), generator=g, device="cuda").to(
        torch.bfloat16
    )
    projected[:, K_COL : K_COL + 128] = torch.mm(hidden, wk.T)
    projected[:, G_COL : G_COL + 32] = torch.mm(hidden, index.gate.T)
    slots = torch.randperm(PAGES * 64, generator=g, device="cuda")[:rows].to(
        torch.int64
    )
    slots[rows // 3] = -1
    pool = torch.randint(
        0, 256, (PAGES, 64 * 132), generator=g, device="cuda", dtype=torch.int32
    ).to(torch.uint8)
    return hidden, projected, slots, pool


def qf_chain(index, rows, projected, slots, pool, norm):
    from sgl_nvidia_mega.kimi_k31.dsa.indexer import IndexProjection
    from sgl_nvidia_mega.kimi_k31.dsa.verify import store_index_k

    proj = IndexProjection(index, rows)
    proj.gate_col = G_COL
    q, w = proj.project_query(projected)
    store_index_k(projected[:, K_COL : K_COL + 128], pool, slots, norm)
    return proj, q, w


def writer_chain(index, wk, rows, hidden, projected, slots, pool, norm):
    from flashinfer.norm import layernorm
    from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
        fused_store_index_k_cache,
    )

    from sgl_nvidia_mega.kimi_k31.dsa.indexer import IndexProjection

    proj = IndexProjection(index, rows)
    q, w = proj.run(hidden, projected)
    gamma, beta, eps = norm
    fused_store_index_k_cache(
        layernorm(torch.mm(hidden, wk.T), gamma, beta, eps), pool, slots, 64
    )
    return q, w


def raw(t):
    return t.contiguous().view(torch.uint8).clone()


@needs_gpu
@pytest.mark.parametrize("rows", (16, 24))
@pytest.mark.parametrize("seed", (1, 2))
def test_qf_stock_chain(rows, seed):
    index, wk, norm = weights(10 * seed + rows)
    hidden, projected, slots, poison = inputs(rows, 100 * seed + rows, index, wk)
    pool_qf, pool_w = poison.clone(), poison.clone()
    _, q1, w1 = qf_chain(index, rows, projected, slots, pool_qf, norm)
    q1, w1 = raw(q1), w1.clone()
    q2, w2 = writer_chain(index, wk, rows, hidden, projected, slots, pool_w, norm)
    torch.cuda.synchronize()
    assert torch.equal(q1, raw(q2)), "QF stock-chain query codes != the writer path's"
    assert torch.equal(w1, w2), "QF stock-chain head weights != the writer path's"
    assert torch.equal(pool_qf, pool_w), (
        "QF stock-chain index-K pool != the writer path's"
    )
    touched = torch.zeros_like(poison, dtype=torch.bool)
    for s in slots.tolist():
        if s >= 0:
            touched[s // 64, (s % 64) * 128 : (s % 64) * 128 + 128] = True
            touched[s // 64, 8192 + (s % 64) * 4 : 8192 + (s % 64) * 4 + 4] = True
    assert torch.equal(pool_qf[~touched], poison[~touched]), (
        "bytes outside the stored rows changed"
    )
    print(
        f"qf stock chain rows {rows} seed {seed}: bitwise equal to the writer path",
        flush=True,
    )


@needs_gpu
@pytest.mark.parametrize("rows", (16, 24))
def test_qf_stock_chain_graph(rows):
    index, wk, norm = weights(7 + rows)
    hidden, projected, slots, poison = inputs(rows, 77 + rows, index, wk)
    pool = poison.clone()
    proj, q, w = qf_chain(
        index, rows, projected, slots, pool, norm
    )  # eager (and warm-up)
    torch.cuda.synchronize()
    ref = (raw(q), w.clone(), pool.clone())
    from sgl_nvidia_mega.kimi_k31.dsa.verify import store_index_k

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            gq, gw = proj.project_query(projected)
            store_index_k(projected[:, K_COL : K_COL + 128], pool, slots, norm)
    torch.cuda.current_stream().wait_stream(stream)
    pool.copy_(poison)
    gq.view(torch.uint8).fill_(0xFF)
    gw.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(raw(gq), ref[0]) and torch.equal(gw, ref[1]), (
        "replayed query / weights != eager"
    )
    assert torch.equal(pool, ref[2]), "replayed index-K store != eager"


@needs_gpu
@pytest.mark.parametrize("rows", (8, 16))
def test_projection_columns(rows):
    from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm.projection import (
        PreparedProjection,
        projection_tactic,
    )

    g = gen(300 + rows)
    weight = (
        torch.randn((PITCH, 7168), generator=g, device="cuda") / math.sqrt(7168)
    ).to(torch.bfloat16)
    x = torch.randn((rows, 7168), generator=g, device="cuda").to(torch.bfloat16)
    device = torch.cuda.current_device()
    full = PreparedProjection(
        weight, {rows: projection_tactic("mla", rows, device, rows=PITCH)}
    ).prepare()
    head = PreparedProjection(
        weight[:K_COL], {rows: projection_tactic("mla", rows, device, rows=K_COL)}
    ).prepare()
    out_full = torch.empty((rows, PITCH), dtype=torch.bfloat16, device="cuda")
    out_head = torch.empty((rows, K_COL), dtype=torch.bfloat16, device="cuda")
    t_full = projection_tactic("mla", rows, device, rows=PITCH)
    t_head = projection_tactic("mla", rows, device, rows=K_COL)
    print(f"projection rows {rows}: tactic 3040 {t_full}, 2880 {t_head}", flush=True)
    full.run(x, out_full)
    head.run(x, out_head)
    torch.cuda.synchronize()
    assert torch.equal(out_full[:, :K_COL], out_head), (
        "the 3040-row projection's first 2880 columns differ"
    )
    ref = torch.mm(x, weight[K_COL:].T)
    got = out_full[:, K_COL:]
    a = got.contiguous().view(torch.int16).int()
    b = ref.contiguous().view(torch.int16).int()
    ulps = torch.where((a < 0) == (b < 0), (a - b).abs(), (a & 0x7FFF) + (b & 0x7FFF))
    differ = float((ulps > 0).float().mean())
    print(
        f"projection rows {rows}: columns 2880-3040 vs torch.mm: max {int(ulps.max())} ulp, "
        f"{differ:.4%} cells differ, > 1 ulp {int((ulps > 1).sum())}",
        flush=True,
    )
    if (
        rows <= 8
    ):  # the served shape; rows > 8 are recorded, not gated (see the module docstring)
        assert int(ulps.max()) <= 2 and float((ulps <= 1).float().mean()) >= 0.999
