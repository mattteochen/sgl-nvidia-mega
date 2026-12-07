# SPDX-License-Identifier: Apache-2.0
"""The draft MLA sublayer in one launch (``DraftAttention.run_fused``: ``DraftMlaAttention``)
against the three-launch chain on the same inputs (``DraftAttention.run``: DraftMlaQuery,
the SWA core SGLang runs (trtllm-gen sparse MLA through ``dcp_trtllm_sparse_attention``,
as ``_forward_sliding_window`` calls it), DraftMlaValue), and both against an FP64
reference of the core + W_UV computed from the same FP8 query and FP8 cache bytes.

GPU test (skipped without an SM100-family GPU); one GPU. The draft attention
is rank-local, so one GPU runs the production shapes of one rank: 6 heads, q_lora 1536,
kv_lora 512, rope 64, v 128, block 8 rows per request. Weights are random (scaled to keep
the logits in a realistic range); the window list is built as mla_window_sparse_indices
builds it over a per-request KV ring of window + 8 rows (row 0 the sink).

Gates, fixed before the first run:
- the FP8 query bytes and every cache byte after the launch: BITWISE equal to the three-launch
  chain (the fused kernel keeps DraftMlaQuery's query and insert);
- the value output [rows, 6 * 128] against the FP64 reference: relative RMS error of the
  fused kernel <= 1.1 x the chain's on the same case, and <= 1e-2;
- every value finite.
Cases: windows 1, 8, 300, 1024 at a full window; the first round (the window holds only
the block); a wrapped ring; a window clipped by min_pos (prefix-cache hit); 1, 2 and 3
requests (one, two and four request slots per 16 / 32-row tile).
"""

import math

import pytest
import torch

from sgl_nvidia_mega.kimi_k31.sm103.draft.attention import DraftAttention
from sgl_nvidia_mega.kimi_k31.sm103.draft.chain import DraftShapes
from sgl_nvidia_mega.kimi_k31.sm103.draft.tactics import draft_tactic

HEADS, Q, HIDDEN = 6, 8, 7168
SCALE = 1 / math.sqrt(192)
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU (thread-block clusters, trtllm-gen MLA)",
)


def gen(seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return g


def weights(g):
    def randn(*shape, scale):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()

    return type(
        "W",
        (),
        dict(
            fused_a=randn(2112, HIDDEN, scale=0.02),
            q_a_norm=(1 + randn(1536, scale=0.1).float()).bfloat16(),
            q_b=randn(HEADS * 192, 1536, scale=0.04),
            kv_a_norm=(1 + randn(512, scale=0.1).float()).bfloat16(),
            kv_b=randn(HEADS * 256, 512, scale=0.06),
        ),
    )


def rope_cache(positions):
    inv = 1.0 / (10000 ** (torch.arange(0, 64, 2, device="cuda").float() / 64))
    angles = torch.arange(positions, device="cuda").float()[:, None] * inv[None]
    return torch.cat([angles.cos(), angles.sin()], dim=1).contiguous()


def window_lists(requests, p0, window, min_pos, ring):
    """indices [rows, top_k] (flat ring rows, ascending positions, -1 after), counts [rows],
    and the block rows' slots: mla_window_sparse_indices at DCP 1 over a ring."""
    top_k = -(-(window + 1) // 4) * 4
    rows = requests * Q
    indices = torch.full((rows, top_k), -1, dtype=torch.int32)
    counts = torch.zeros(rows, dtype=torch.int32)
    slots = torch.zeros(rows, dtype=torch.int64)
    for r in range(requests):
        for t in range(Q):
            pos = p0[r] + t
            lo = max(pos - window, min_pos[r], 0)
            keys = [1 + r * ring + k % ring for k in range(lo, pos + 1)]
            indices[r * Q + t, : len(keys)] = torch.tensor(keys, dtype=torch.int32)
            counts[r * Q + t] = len(keys)
            slots[r * Q + t] = 1 + r * ring + pos % ring
    return indices.cuda(), counts.cuda(), slots.cuda()


def reference(query, cache, indices, counts, w_uv):
    """FP64 core + W_UV from the FP8 query and cache bytes."""
    q = query.view(torch.float8_e4m3fn).double()  # [rows, heads, 576]
    kv = cache.view(-1, 576).view(torch.float8_e4m3fn).double()
    out = torch.empty(q.shape[0], HEADS, 512, dtype=torch.float64, device="cuda")
    for row in range(q.shape[0]):
        keys = kv[indices[row, : counts[row]].long()]  # [n, 576]
        probs = torch.softmax(q[row] @ keys.T * SCALE, dim=-1)  # [heads, n]
        out[row] = probs @ keys[:, :512]
    value = torch.einsum("rhl,hlv->rhv", out, w_uv.double())
    return value.reshape(q.shape[0], HEADS * 128)


def run_case(requests, window, p0, *, min_pos=None, seed=0):
    from sglang.srt.layers.attention.dsa.dsa_dcp import dcp_trtllm_sparse_attention

    g = gen(seed)
    shapes = DraftShapes(tp=16, rank=0, requests=requests, window=window)
    device = torch.device("cuda")
    attention = DraftAttention(
        weights(g), shapes, draft_tactic("fused_a", device), device
    )
    rows = shapes.tokens
    ring = window + Q
    min_pos = min_pos or [0] * requests
    indices, counts, slots = window_lists(requests, p0, window, min_pos, ring)
    total = -(-(1 + requests * ring) // 64) * 64
    cache = torch.randn(total, 1, 576, device="cuda", generator=g) * 0.5
    cache = cache.to(torch.float8_e4m3fn).view(torch.uint8)
    x = (torch.randn(rows, HIDDEN, device="cuda", generator=g)).bfloat16()
    positions = torch.tensor(
        [p0[r] + t for r in range(requests) for t in range(Q)], device="cuda"
    )
    cos_sin = rope_cache(max(p0) + Q + 1)
    workspace = torch.zeros(512 << 20, dtype=torch.uint8, device="cuda")

    def core(query, latent):
        out = dcp_trtllm_sparse_attention(
            query=query.view(torch.float8_e4m3fn).view(rows, 1, HEADS, 576),
            block_tables=indices.unsqueeze(1),
            seq_lens=counts,
            cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32, device="cuda"),
            kv_cache=cache_today.view(torch.float8_e4m3fn).view(-1, 1, 64, 576),
            workspace_buffer=workspace,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            max_seq_len=indices.shape[1],
            sparse_mla_top_k=indices.shape[1],
            bmm1_scale=SCALE,
            backend="trtllm-gen",
        )[0]
        latent.copy_(out.view(latent.shape))

    cache_today = cache.clone()
    out_today = torch.empty(rows, HEADS * 128, dtype=torch.bfloat16, device="cuda")
    attention.run(x, positions, cos_sin, cache_today, slots, core, out_today)
    torch.cuda.synchronize()
    query_today = attention.query.clone()

    cache_fused = cache.clone()
    out_fused = torch.full_like(out_today, float("nan"))
    attention.query.fill_(0)
    window_args = (indices, counts, SCALE, 1.0)
    attention.run_fused(
        x, positions, cos_sin, cache_fused, slots, window_args, out_fused
    )
    torch.cuda.synchronize()

    assert torch.equal(attention.query, query_today), "FP8 query bytes"
    assert torch.equal(cache_fused, cache_today), "cache bytes"
    assert torch.isfinite(out_fused.float()).all()
    ref = reference(query_today, cache_today, indices, counts, attention.w_uv)
    rel = lambda out: ((out.double() - ref).norm() / ref.norm()).item()
    today, fused = rel(out_today), rel(out_fused)
    print(
        f"requests={requests} window={window} p0={p0} min_pos={min_pos}: "
        f"rel RMS vs FP64 today {today:.3e}, fused {fused:.3e}"
    )
    assert fused <= 1.1 * today, f"fused {fused} > 1.1 x today {today}"
    assert fused <= 1e-2, f"fused {fused}"


@needs_gpu
@pytest.mark.parametrize("window", [1, 8, 300, 1024])
def test_full_window(window):
    run_case(1, window, [window + 40], seed=window)


@needs_gpu
def test_first_round():
    run_case(1, 1024, [0], seed=1)


@needs_gpu
def test_wrapped_ring():
    run_case(1, 1024, [3 * (1024 + Q) + 5], seed=2)


@needs_gpu
def test_min_pos():
    run_case(1, 1024, [2000], min_pos=[1900], seed=3)


@needs_gpu
@pytest.mark.parametrize("requests", [2, 3])
def test_requests(requests):
    p0 = [1500 + 37 * r for r in range(requests)]
    run_case(requests, 1024, p0, seed=10 + requests)
