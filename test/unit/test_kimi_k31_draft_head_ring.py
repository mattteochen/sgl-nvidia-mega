# SPDX-License-Identifier: Apache-2.0
"""K3.1 DFlash draft head-space window cache: the cache-side wiring on CPU with this SGLang's real classes
(ReqToTokenPool; the attribute contracts of ForwardBatch / ScheduleBatch / TRTLLMMLABackend / RadixAttention),
the GPU kernels and the backend's window builder stubbed.

- allocation per layer [req_to_token rows, window + 16, 1600]; off (S2) for a draft KV ring and above the
  memory limit; row 0 of req_to_token (the rows padded graph batches carry) is never handed out;
- the first-round fill takes the production key list of block row 0 (``_window_sparse_indices``): src = the
  listed slots without the last (row 0's own), dst = ring * R + (p0 - (count - 1) + k) % R, padding src -1;
  it fills nothing (False) before the rings exist or while a layer's attention is missing;
- the runtime fills a request once per req_generation (decode batches without seq_lens_cpu included) and
  drops it again after a draft forward that did not run the head path;
- the chain picks run_head with the layer's ring and the batch's ring ids."""

import inspect
import logging
import types
from unittest import mock

import pytest
import torch

NS = types.SimpleNamespace
LAYERS, HEADS, WINDOW, POOL, TOPK = 5, 6, 1023, 8192, 1024


def _serving(sv, req_pool, window_builder, *, ring=None):
    obj = object.__new__(sv.DraftLayersOnChain)
    obj.model = NS(
        layers=[NS(self_attn=NS(attn_mqa=NS(sliding_window_size=WINDOW, layer_id=0)))]
    )
    attn = [
        NS(kv_b=torch.zeros(HEADS, 256, 512, dtype=torch.bfloat16), k_scale=1.0)
        for _ in range(LAYERS)
    ]
    obj.chain = NS(shapes=NS(heads=HEADS), layers=[NS(attention=a) for a in attn])
    obj._caches = [torch.zeros(POOL, 1, 576, dtype=torch.uint8) for _ in range(LAYERS)]
    obj.device = torch.device("cpu")
    obj._hcaches, obj._req_to_token, obj._head_used = None, None, {}
    backend = NS(
        req_to_token=req_pool.req_to_token,
        _draft_kv_ring=ring,
        _window_index_cache="stale",
        _window_sparse_indices=window_builder,
    )
    return obj, backend


def test_attribute_contracts():
    from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    fb, sb = inspect.getsource(ForwardBatch), inspect.getsource(ScheduleBatch)
    assert "    req_pool_indices:" in fb and "    batch_size:" in fb
    assert "    req_to_token_pool:" not in fb
    assert all(
        f"    {f}:" in sb
        for f in ("req_pool_indices_cpu", "seq_lens_cpu", "seq_lens", "reqs")
    )
    assert "self.req_to_token = " in inspect.getsource(TRTLLMMLABackend.__init__)
    assert hasattr(TRTLLMMLABackend, "_window_sparse_indices")
    assert "self.sliding_window_size" in inspect.getsource(RadixAttention.__init__)
    pool = ReqToTokenPool(size=4, row_width=16, device="cpu", enable_memory_saver=False)
    assert (
        0 not in pool.free_slots
    )  # padded graph rows read / write ring 0: no request owns it


def test_allocation_and_fill():
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    from sgl_nvidia_mega.kimi_k31.draft import serving as sv
    from sgl_nvidia_mega.kimi_k31.sm103.draft import hscore

    req_pool = ReqToTokenPool(
        size=4, row_width=4096, device="cpu", enable_memory_saver=False
    )
    seen = []

    def window_builder(
        layer, batch
    ):  # the production list of row 0: slots 100 + p, positions max(0, p0 - W)..p0
        seen.append(
            (layer.layer_id, batch.req_pool_indices.tolist(), batch.positions.tolist())
        )
        n = batch.positions.shape[0]
        indices = torch.full((n, TOPK), -1, dtype=torch.int32)
        counts = torch.zeros(n, dtype=torch.int32)
        for i, p0 in enumerate(batch.positions.tolist()):
            plist = list(range(max(0, p0 - WINDOW), p0 + 1))
            indices[i, : len(plist)] = torch.tensor(
                [100 + p for p in plist], dtype=torch.int32
            )
            counts[i] = len(plist)
        return indices, counts

    obj, backend = _serving(sv, req_pool, window_builder)
    calls = []

    def fake_compile(rows, heads, latent_slots, head_rows, index):
        calls.append(("compile", rows, latent_slots, head_rows))

        def run(kv, kv_b, src, dst, hc, k_scale, s):
            calls.append(("run", src.clone(), dst.clone()))

        return run

    ident = lambda t, *a: t  # noqa: E731
    patches = (
        mock.patch.object(hscore, "compile_head_fill", fake_compile),
        mock.patch("sgl_nvidia_mega.kimi_k31.sm103.k3.common.host.to_cute", ident),
        mock.patch(
            "sgl_nvidia_mega.kimi_k31.sm103.k3.common.host.stream", lambda d: None
        ),
    )
    with patches[0], patches[1], patches[2]:
        assert (
            obj.draft_head_fill(
                torch.tensor([2]), torch.tensor([3000]), torch.tensor([3000])
            )
            is False
        )  # no rings yet
        records = []
        handler = logging.Handler()
        handler.emit = lambda rec: records.append(rec.getMessage())
        logging.getLogger(sv.__name__).addHandler(handler)
        logging.getLogger(sv.__name__).setLevel(logging.INFO)
        try:
            with mock.patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ):
                assert obj._head_caches() is True
        finally:
            logging.getLogger(sv.__name__).removeHandler(handler)
        R = WINDOW + 16
        assert any("draft head-space window cache" in m for m in records)
        assert [tuple(h.shape) for h in obj._hcaches] == [
            (5, R, hscore.head_row(HEADS))
        ] * LAYERS
        assert (
            obj.draft_head_fill(
                torch.tensor([2, 3]),
                torch.tensor([3000, 100]),
                torch.tensor([3000, 100]),
            )
            is True
        )
        assert (
            backend._window_index_cache is None
        )  # the next forward builds its own list
        assert seen == [(0, [2, 3], [3000, 100])]
        runs = [c for c in calls if c[0] == "run"]
        assert len(runs) == LAYERS
        assert all(
            c[1] == 2 * TOPK and c[2] == POOL and c[3] == 5 * R
            for c in calls
            if c[0] == "compile"
        )
        src, dst = runs[0][1].view(2, TOPK), runs[0][2].view(2, TOPK)
        p2 = torch.arange(
            3000 - WINDOW, 3000
        )  # row 0 at 3000 sees 3000 - W .. 3000; 3000 itself is the block's
        assert torch.equal(src[0, :WINDOW], 100 + p2) and bool(
            (src[0, WINDOW:] == -1).all()
        )
        assert torch.equal(dst[0, :WINDOW], 2 * R + p2 % R)
        p3 = torch.arange(0, 100)
        assert torch.equal(src[1, :100], 100 + p3) and bool((src[1, 100:] == -1).all())
        assert torch.equal(dst[1, :100], 3 * R + p3)
        obj.chain.layers[1].attention = None
        calls.clear()
        assert (
            obj.draft_head_fill(
                torch.tensor([2]), torch.tensor([3000]), torch.tensor([3000])
            )
            is False
            and not calls
        )


@pytest.mark.parametrize("capturing", [True, False])
def test_head_path_switch_on(capturing):
    """The head path engages in the first capture (rings allocated there, filled before any replay) and,
    without a capture, from the second eager forward on (the first allocates the rings unfilled: S2)."""
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    from sgl_nvidia_mega.kimi_k31.draft import serving as sv

    req_pool = ReqToTokenPool(
        size=4, row_width=16, device="cpu", enable_memory_saver=False
    )
    obj, backend = _serving(sv, req_pool, None)
    with mock.patch(
        "sglang.srt.model_executor.forward_context.get_attn_backend",
        return_value=backend,
    ):
        assert obj._head_path_on("window", capturing) is capturing
        assert obj._head_path_on("window", capturing) is True
        assert (
            obj._head_path_on(None, capturing) is False
        )  # no window list: S2 / today's path


@pytest.mark.parametrize("why", ["ring", "memory"])
def test_head_path_off(why):
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    from sgl_nvidia_mega.kimi_k31.draft import serving as sv

    req_pool = ReqToTokenPool(
        size=4, row_width=16, device="cpu", enable_memory_saver=False
    )
    obj, backend = _serving(
        sv, req_pool, None, ring=NS(rows_per_req=1040) if why == "ring" else None
    )
    limit = 1 if why == "memory" else sv.HEAD_CACHE_LIMIT
    with (
        mock.patch(
            "sglang.srt.model_executor.forward_context.get_attn_backend",
            return_value=backend,
        ),
        mock.patch.object(sv, "HEAD_CACHE_LIMIT", limit),
    ):
        assert obj._head_caches() is False
    assert obj._hcaches == []
    assert (
        obj.draft_head_fill(torch.tensor([2]), torch.tensor([30]), torch.tensor([30]))
        is True
    )  # off: nothing to keep


def test_runtime_fill_and_drop():
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    from sgl_nvidia_mega.kimi_k31.dflash import runtime as rt

    req_pool = ReqToTokenPool(
        size=4, row_width=16, device="cpu", enable_memory_saver=False
    )
    filled, used = [], {1: True}
    chain = NS(
        draft_head_fill=lambda reqs, pos, lens: (
            filled.append((reqs.tolist(), pos.tolist(), lens.tolist())) or True
        ),
        head_path_used=lambda bs: used.get(bs, False),
    )
    r = object.__new__(rt.K31DFlashRuntime)
    r._draft_chain, r._head_valid = chain, {}
    r._target_worker = NS(model_runner=NS(req_to_token_pool=req_pool))
    block = NS(positions=torch.arange(3000, 3008))
    batch = NS(
        req_pool_indices_cpu=torch.tensor([2]),
        seq_lens_cpu=None,
        seq_lens=torch.tensor([3000]),
        req_pool_indices=torch.tensor([2]),
        reqs=[None],
    )
    r._fill_head_rows(batch, block, 1)
    r._fill_head_rows(batch, block, 1)
    assert filled == [
        ([2], [3000], [3000])
    ]  # once per req_generation, row 0's position, device lengths
    r._drop_head_rows(batch, 1)  # bs 1 ran the head path: still valid
    r._fill_head_rows(batch, block, 1)
    assert len(filled) == 1
    used[1] = False  # a round without the head path: refill before the next one
    r._drop_head_rows(batch, 1)
    r._fill_head_rows(batch, block, 1)
    assert len(filled) == 2
    req_pool.req_generation[2] += 1  # the row reused by a new request
    r._fill_head_rows(batch, block, 1)
    assert len(filled) == 3


def test_chain_picks_run_head():
    from sgl_nvidia_mega.kimi_k31.sm103.draft import chain as ch

    picked = []
    layer = NS(
        attention=NS(
            run_head=lambda *a: picked.append(("head", a)),
            run_fused=lambda *a: picked.append(("fused", a)),
            run=lambda *a: picked.append(("run", a)),
        ),
        weights=None,
    )
    fake = NS(x_attn="x", cos_sin="cs", value="v")
    kv = ch.DraftKV(
        pool=[torch.zeros(8, 576)] * 2,
        ctx_len=0,
        window_slots=None,
        block_slots=None,
        hpool=["h0", "h1"],
        ring_ids="ring",
    )
    ch.DraftChain._attention(
        fake, 1, layer, "pos", kv, "slots", None, lambda i: f"w{i}", None
    )
    assert (
        picked[0][0] == "head" and picked[0][1][6] == "h1" and picked[0][1][7] == "ring"
    )
    kv.hpool = None
    ch.DraftChain._attention(
        fake, 1, layer, "pos", kv, "slots", None, lambda i: f"w{i}", None
    )
    assert picked[1][0] == "fused"  # S2 where the head path is off
