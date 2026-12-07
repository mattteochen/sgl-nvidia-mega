# SPDX-License-Identifier: Apache-2.0
"""The draft attention over a head-space window cache: ``DraftHeadFill`` and the sublayer
``DraftAttention.run_head`` (``DraftHeadCoreR``) against FP64.

GPU test (skipped without an SM100-family GPU); one GPU, one rank's shapes: 6 heads,
query 192 (nope 128 | rope 64), value 128, 8 rows per request. The head cache is a per-request ring
[rings, R, head_row] indexed by position (row p % R, R = window + 16); the latent pool is a plain
FP8 pool addressed by SGLang's window lists (slots), as on a deployment without a draft KV ring.

Gates, fixed before the first run: every value finite; relative RMS error to FP64 <= 5e-3 for the
core and the fill, <= 1e-2 for the sublayer (BF16 query, BF16 P); nothing written past the rows.
Cases: the fill over 1 / 16 / 37 rows with skipped rows; the sublayer at windows 1024 / 300, a 3-position
history and a long one, with the refreshed rows' head rows deliberately stale (only the in-launch refresh can
fix them), their write-back checked and another request's ring untouched.
"""

import math

import cutlass
import pytest
import torch

from sgl_nvidia_mega.kimi_k31.sm103.draft.hscore import (
    LATENT,
    NOPE,
    QK,
    ROPE,
    ROW,
    VDIM,
    compile_head_fill,
    head_row,
)
from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import stream, to_cute

HEADS, Q = 6, 8
SCALE = 1 / math.sqrt(QK)
HR = head_row(HEADS)
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU",
)


def window_lists(requests, window, p0, pool_base):
    """indices [rows, top_k] (latent slots; request r's position p at pool_base[r] + p), counts [rows],
    block slots [rows], per-row position lists: row t sees positions max(0, p_t - window) .. p_t."""
    top_k = -(-(window + 1) // 4) * 4
    rows = requests * Q
    indices = torch.full((rows, top_k), -1, dtype=torch.int32)
    counts = torch.zeros(rows, dtype=torch.int32)
    slots = torch.zeros(rows, dtype=torch.int64)
    lists = []
    for r in range(requests):
        for t in range(Q):
            pos = p0[r] + t
            plist = list(range(max(pos - window, 0), pos + 1))
            indices[r * Q + t, : len(plist)] = torch.tensor(
                [pool_base[r] + p for p in plist], dtype=torch.int32
            )
            counts[r * Q + t] = len(plist)
            slots[r * Q + t] = pool_base[r] + pos
            lists.append((r, plist))
    return indices.cuda(), counts.cuda(), slots.cuda(), lists


@needs_gpu
@pytest.mark.parametrize("rows", [1, 16, 37])
def test_head_fill(rows):
    """DraftHeadFill: head rows of latent rows ``src`` into flattened cache rows ``dst`` (K_nope | V =
    kv_b[h] c, k_pe dequantized) vs FP64 from the same bytes; other rows untouched; src -1 skipped."""
    torch.cuda.set_device(0)
    g = torch.Generator(device="cuda").manual_seed(rows)
    pool, head_rows, k_scale = 96, 64, 0.05
    kv = (
        (torch.randn(pool, ROW, device="cuda", generator=g) * 4)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    kv_b = (
        torch.randn(HEADS, NOPE + VDIM, LATENT, device="cuda", generator=g) * 0.05
    ).to(torch.bfloat16)
    src = torch.randperm(pool, device="cuda", generator=g)[:rows].to(torch.int64)
    dst = torch.randperm(head_rows, device="cuda", generator=g)[:rows].to(torch.int64)
    if rows > 1:
        src[1] = -1
    hcache = torch.full((head_rows, HR), 3.0, dtype=torch.bfloat16, device="cuda")
    code = compile_head_fill(rows, HEADS, pool, head_rows, 0)
    code(
        to_cute(kv, 16),
        to_cute(kv_b),
        to_cute(src, 8),
        to_cute(dst, 8),
        to_cute(hcache),
        cutlass.Float32(k_scale),
        stream(kv.device),
    )
    torch.cuda.synchronize()
    c = kv.view(torch.float8_e4m3fn).double() * k_scale
    written = {int(d): int(s) for s, d in zip(src.tolist(), dst.tolist()) if s >= 0}
    for d in range(head_rows):
        row = hcache[d].double()
        if d not in written:
            assert bool((hcache[d] == 3.0).all()), f"row {d} written"
            continue
        s = written[d]
        assert torch.allclose(row[:ROPE], c[s, LATENT:], rtol=1e-2, atol=1e-3)
        for h in range(HEADS):
            b = ROPE + h * (NOPE + VDIM)
            ref = kv_b[h].double() @ c[s, :LATENT]
            got = row[b : b + NOPE + VDIM]
            rel = ((got - ref).norm() / ref.norm()).item()
            assert rel <= 5e-3, (d, h, rel)


def _weights(g, hidden=7168):
    def randn(*shape, scale):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()

    return type(
        "W",
        (),
        dict(
            fused_a=randn(2112, hidden, scale=0.02),
            q_a_norm=(1 + randn(1536, scale=0.1).float()).bfloat16(),
            q_b=randn(HEADS * 192, 1536, scale=0.04),
            kv_a_norm=(1 + randn(512, scale=0.1).float()).bfloat16(),
            kv_b=randn(HEADS * 256, 512, scale=0.06),
        ),
    )


def _rope_cache(positions):
    inv = 1.0 / (10000 ** (torch.arange(0, 64, 2, device="cuda").float() / 64))
    angles = torch.arange(positions, device="cuda").float()[:, None] * inv[None]
    return torch.cat([angles.cos(), angles.sin()], dim=1).contiguous()


@needs_gpu
@pytest.mark.parametrize(
    "window,p0", [(1024, 2000), (300, 500), (1024, 3), (1024, 5000)]
)
def test_sublayer_head_path(window, p0):
    """DraftAttention.run_head (fused_a -> BF16 head query + FP8 insert -> DraftHeadCoreR) against FP64
    attention on its own BF16 query and the latent bytes the step leaves in the pool (keys / values
    up-projected by kv_b in FP64), with the refreshed rows' head rows stale beforehand; and the rows
    the core wrote back against DraftHeadFill of the same latent rows."""
    from sgl_nvidia_mega.kimi_k31.sm103.draft.attention import DraftAttention
    from sgl_nvidia_mega.kimi_k31.sm103.draft.chain import DraftShapes
    from sgl_nvidia_mega.kimi_k31.sm103.draft.tactics import draft_tactic

    torch.cuda.set_device(0)
    g = torch.Generator(device="cuda").manual_seed(window + p0)
    shapes = DraftShapes(tp=16, rank=0, requests=1, window=window)
    device = torch.device("cuda")
    attention = DraftAttention(
        _weights(g), shapes, draft_tactic("fused_a", device), device
    )
    rows, R = shapes.tokens, window + 16
    base = [5]  # the request's position p sits at latent slot 5 + p
    indices, counts, slots, lists = window_lists(1, window, [p0], base)
    total = -(-(base[0] + p0 + Q + 1) // 64) * 64
    cache = (
        (torch.randn(total, 1, 576, device="cuda", generator=g) * 0.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    x = torch.randn(rows, 7168, device="cuda", generator=g).bfloat16()
    positions = torch.tensor([p0 + t for t in range(Q)], device="cuda")
    cos_sin = _rope_cache(p0 + Q + 1)
    rings = 2  # ring 1 is the request's; ring 0 stays untouched
    ring_ids = torch.tensor([1], dtype=torch.int32, device="cuda")
    hcache = torch.zeros(rings, R, HR, dtype=torch.bfloat16, device="cuda")
    # earlier rounds / the first-round fill: the window's positions before the block
    past = lists[0][1][:-1]
    src = torch.tensor([base[0] + p for p in past], dtype=torch.int64, device="cuda")
    dst = torch.tensor([R + p % R for p in past], dtype=torch.int64, device="cuda")
    flat_h = hcache.view(rings * R, HR)
    if len(past):
        compile_head_fill(len(past), HEADS, total, rings * R, 0)(
            to_cute(cache.view(-1, 576), 16),
            to_cute(attention.kv_b),
            to_cute(src, 8),
            to_cute(dst, 8),
            to_cute(flat_h),
            cutlass.Float32(1.0),
            stream(device),
        )
    refreshed = past[-8:] + [p0 + t for t in range(Q)]
    hcache[1, torch.tensor([p % R for p in refreshed], device="cuda")] = (
        5.0  # stale: the core must refresh them
    )
    untouched = hcache[0].clone()
    out = torch.full(
        (rows, HEADS * VDIM), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    attention.run_head(
        x,
        positions,
        cos_sin,
        cache,
        slots,
        (indices, counts, SCALE, 1.0),
        hcache,
        ring_ids,
        out,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    assert torch.equal(hcache[0], untouched), "another request's ring was written"
    lat = cache.view(-1, 576).view(torch.float8_e4m3fn).double()
    kv_b = attention.kv_b.double()
    q = attention.hquery.double()
    ref = torch.zeros(rows, HEADS * VDIM, dtype=torch.float64, device="cuda")
    for t, (_, plist) in enumerate(lists):
        c = lat[torch.tensor([base[0] + p for p in plist], device="cuda")]
        for h in range(HEADS):
            k = torch.cat([c[:, :LATENT] @ kv_b[h, :NOPE].T, c[:, LATENT:]], dim=1)
            v = c[:, :LATENT] @ kv_b[h, NOPE:].T
            p = torch.softmax((k @ q[t, h]) * SCALE, 0)
            ref[t, h * VDIM : (h + 1) * VDIM] = p @ v
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    print(f"window {window} p0 {p0}: head path rel RMS vs FP64 {rel:.2e}")
    assert rel <= 1e-2, rel
    check = torch.zeros(len(refreshed), HR, dtype=torch.bfloat16, device="cuda")
    rsrc = torch.tensor(
        [base[0] + p for p in refreshed], dtype=torch.int64, device="cuda"
    )
    rdst = torch.arange(len(refreshed), dtype=torch.int64, device="cuda")
    compile_head_fill(len(refreshed), HEADS, total, len(refreshed), 0)(
        to_cute(cache.view(-1, 576), 16),
        to_cute(attention.kv_b),
        to_cute(rsrc, 8),
        to_cute(rdst, 8),
        to_cute(check),
        cutlass.Float32(1.0),
        stream(device),
    )
    torch.cuda.synchronize()
    got = hcache[1, torch.tensor([p % R for p in refreshed], device="cuda")].double()
    err = ((got - check.double()).norm() / check.double().norm()).item()
    assert err <= 1e-2, f"written-back head rows vs DraftHeadFill: {err}"
