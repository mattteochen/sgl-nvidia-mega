# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GPU checks of the K3.1 split sparse MLA core (kimi_k31/dsa/sparse_mla6.cuh, SparseMla6) and MlaValueFold
(kimi_k31/sm103/k3/mla/value.py), launched as dsa/verify.py launches them, against an fp64 reference and against the
padded build (trtllm-gen 16-head core + MlaValue, the call dsa/verify.py makes with padded_core=True).

Needs one SM100-family GPU; skipped on the CPU runner.

Reference: per query row, fp64 softmax attention over the row's valid selected keys (j < min(len, 2048), slot >= 0),
scale bmm1 = 192^-0.5, V = the first 512 key bytes, times bmm2; the output is that latent through W_UV times
sigmoid(gate), zero for rows whose request length is 0.

Tolerances (fixed before any run, never loosened):
- the core's partials merged on the host in fp64 vs the fp64 latent: every (row, head) vector relative L2 <= 0.01;
- the fold's output vs the fp64 output: every row relative L2 <= 0.01, and the split arm's worst row no worse than
  1.25 x the padded arm's worst row (+1e-4) on the same inputs; rows of empty requests exactly 0 in both arms;
- two runs bitwise equal; graph replay bitwise equal to eager;
- coverage: partials / stats / output poisoned (NaN) before every call, none left afterwards; a split's max is -inf
  exactly when its sum is 0.
Stream check (the core -> fold PDL edge orders them only on one stream): the checked first launch is bitwise the
unchecked one; another dependent stream raises and launches nothing (twice, the key stays unmarked); a tvm-ffi launch
stream other than torch's raises; each graph capture is checked again.
PDL: a producer that releases its dependents and writes the selection 100 us later, then the core and the fold on one
stream: the core and the fold still read final values (the partials start poisoned).

Mutations to apply by hand (each must fail this file):
- sparse_mla6.cuh ``RuntimeCheck(launch_stream == expected_stream,`` -> ``(launch_stream == launch_stream,``:
  test_other_stream_trips, test_tvmffi_stream_trips;
- sparse_mla6.py ``key = (device_index, capture)`` -> ``key = (device_index, 0)``: test_capture_rechecks;
- sparse_mla6.py: ``_STREAM_CHECKED.add(key)`` moved before ``run_checked``: test_other_stream_trips;
- value.py MlaValueFold: ``cute.arch.griddepcontrol_wait()`` removed: test_pdl_late_selection;
- sparse_mla6.cuh ``pdl_wait();`` removed: test_pdl_late_selection;
- value.py ``total = total + w * ls[c]`` -> ``total = total + ls[c]``: test_core_and_fold.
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
BMM1, BMM2 = 192.0**-0.5, 0.75
PITCH = 1024  # the head-gate view's row pitch (a column block of a wider projection)


def _modules():
    from sgl_nvidia_mega.kimi_k31.dsa import sparse_mla6 as M
    from sgl_nvidia_mega.kimi_k31.dsa import verify as V

    return M, V


def _fp8(x):
    return x.to(torch.float8_e4m3fn).view(torch.uint8)


def _f64(codes):
    return codes.view(torch.float8_e4m3fn).to(torch.float64)


class Case:
    """Inputs of one layer call: query codes [rows, 6, 576], a page-64 pool, [rows, 2048] slots, causal lengths per row,
    per-request lengths (q rows per request), W_UV [6, 512, 128] (latent axis contiguous) and the gate columns."""

    def __init__(self, rows, kind, seed, pages=4096):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.rows = rows
        self.q = 8 if rows % 8 == 0 else 1
        self.kv = _fp8(torch.randn((pages, PAGE, 576), generator=g, device="cuda"))
        self.query = _fp8(torch.randn((rows, HEADS, 576), generator=g, device="cuda"))
        self.selected = torch.stack(
            [
                torch.randperm(pages * PAGE, generator=g, device="cuda")[:TOPK]
                for _ in range(rows)
            ]
        ).to(torch.int32)
        if kind == "full":
            lengths = 8192 + torch.arange(rows, device="cuda")
        elif (
            kind == "short"
        ):  # stock top-k contract: min(len, 2048) valid slots, then -1
            pattern = [1, 3, 100, 1000, 2047, 2048, 640, 1500]
            lengths = torch.tensor([pattern[r % 8] for r in range(rows)], device="cuda")
        elif kind == "empty_req":  # request 0 has length 0: no valid slot, zero output
            lengths = torch.full((rows,), 9000, device="cuda")
            lengths[: self.q] = 0
        else:
            raise ValueError(kind)
        self.lengths = lengths.to(torch.int32)
        self.valid = torch.clamp(self.lengths, max=TOPK)
        for r in range(rows):
            self.selected[r, int(self.valid[r]) :] = -1
        self.req_lengths = self.lengths[self.q - 1 :: self.q].contiguous()
        uv = torch.randn((HEADS, 128, 512), generator=g, device="cuda") * (
            5.0 / math.sqrt(512)
        )
        self.uv = uv.to(torch.bfloat16).transpose(
            1, 2
        )  # [6, 512, 128], stride (65536, 1, 512)
        wide = torch.randn((rows, PITCH), generator=g, device="cuda").to(torch.bfloat16)
        self.gate = wide[:, 128 : 128 + HEADS * 128]

    def latent64(self):
        flat = _f64(self.kv.view(-1, 576))
        out = torch.zeros((self.rows, HEADS, 512), dtype=torch.float64, device="cuda")
        for r in range(self.rows):
            n = int(self.valid[r])
            if n:
                keys = flat[self.selected[r, :n].long()]
                p = torch.softmax(_f64(self.query[r]) @ keys.T * BMM1, dim=-1)
                out[r] = p @ keys[:, :512]
        return out * BMM2

    def output64(self, latent):
        out = torch.einsum("rhl,hlv->rhv", latent, self.uv.double()).reshape(
            self.rows, -1
        )
        out = out * torch.sigmoid(self.gate.double())
        alive = (self.req_lengths > 0).repeat_interleave(self.q)
        return out * alive[:, None]


def _rel(got, ref):
    """Relative L2 error per vector of the last dim (zero references skipped)."""
    g, r = got.double(), ref.double()
    norm = r.norm(dim=-1)
    keep = norm > 0
    return (g - r).norm(dim=-1)[keep] / norm[keep]


def _merge64(partial, stats):
    """The fold's merge in fp64 (host): latent = sum_c 2^(m_c - M) U_c / sum_c 2^(m_c - M) l_c * bmm2."""
    m, l = stats[..., 0].double(), stats[..., 1].double()
    top = m.max(dim=1, keepdim=True).values
    top = torch.where(torch.isinf(top), torch.zeros_like(top), top)
    w = torch.exp2(m - top)  # [rows, C, H]
    total = (w * l).sum(dim=1)
    acc = (w[..., None] * partial.double()).sum(dim=1)
    return (
        torch.where(total[..., None] > 0, acc / total[..., None], torch.zeros_like(acc))
        * BMM2
    )


def split_arm(case, tokens=None):
    """SparseMla6 + MlaValueFold as dsa/verify.py launches them; ``tokens`` forces a split size (test only)."""
    import cutlass

    from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import layout, stream, to_cute

    M, V = _modules()
    device = torch.device("cuda", torch.cuda.current_device())
    core = M.SparseMla6(device, case.rows, heads=HEADS)
    if tokens is not None:
        core.tokens, core.splits = tokens, M.splits(tokens)
        core.partial = torch.empty(
            (case.rows, core.splits, HEADS, 512), dtype=torch.float32, device="cuda"
        )
        core.stats = torch.empty(
            (case.rows, core.splits, HEADS, 2), dtype=torch.float32, device="cuda"
        )
    fold = V._fold_value(
        case.rows, HEADS, PITCH, layout(case.uv), device.index, case.q, core.splits
    )
    out = torch.empty((case.rows, HEADS * 128), dtype=torch.bfloat16, device="cuda")

    def run():
        partial, stats = core.run(
            case.query, case.kv, case.selected, case.lengths, (BMM1, BMM2)
        )
        fold(
            to_cute(partial, 16),
            to_cute(stats, 8),
            to_cute(case.uv),
            to_cute(case.gate),
            to_cute(case.req_lengths, 4),
            cutlass.Float32(BMM2),
            to_cute(out),
            stream(device),
        )

    return core, out, run


def padded_arm(case):
    """trtllm-gen's 16-head sparse core behind the pad copy, then MlaValue (the padded build)."""
    from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import layout, stream, to_cute

    _, V = _modules()
    device = torch.device("cuda", torch.cuda.current_device())
    mla = V.SparseMla(device, 1 << 17, case.rows, heads=HEADS, top_k=TOPK)
    value = V._padded_value(
        case.rows, HEADS, PITCH, layout(case.uv), device.index, case.q
    )
    out = torch.full(
        (case.rows, HEADS * 128), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    mla.prepare_query(case.query)
    mla.run_core(case.kv, case.selected, case.lengths, (BMM1, BMM2))
    latent = mla.output[:, 0, :HEADS]
    value(
        to_cute(latent),
        to_cute(case.uv),
        to_cute(case.gate),
        to_cute(case.req_lengths, 4),
        to_cute(out),
        stream(device),
    )
    torch.cuda.synchronize()
    return latent.clone(), out


def _same(a, b):
    """Bitwise equal (NaN- and -0-safe)."""
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _poison(*tensors):
    for t in tensors:
        t.fill_(float("nan"))


CASES = [(rows, "full", None) for rows in (1, 5, 8, 16, 32, 64)]
CASES += [(8, kind, t) for kind in ("full", "short") for t in (64, 80, 96, 128, 256)]
CASES += [(16, "empty_req", None), (40, "short", 96), (64, "full", 80)]


@needs_gpu
@pytest.mark.parametrize("rows,kind,tokens", CASES)
def test_core_and_fold(rows, kind, tokens):
    case = Case(rows, kind, seed=rows * 131 + (tokens or 0))
    core, out, run = split_arm(case, tokens)
    _poison(core.partial, core.stats, out)
    run()
    torch.cuda.synchronize()
    assert not bool(torch.isnan(core.partial).any()) and not bool(
        torch.isnan(core.stats).any()
    ), "unwritten partials"
    m, l = core.stats[..., 0], core.stats[..., 1]
    assert bool(((m == -math.inf) == (l == 0)).all()), (
        "a split's max is -inf exactly when its sum is 0"
    )
    assert bool(torch.isfinite(out.float()).all()), "unwritten or non-finite output"
    first = (core.partial.clone(), core.stats.clone(), out.clone())

    ref_latent = case.latent64()
    ref_out = case.output64(ref_latent)
    latent_err = _rel(_merge64(core.partial, core.stats), ref_latent)
    out_err = _rel(out, ref_out)
    padded_latent, padded_out = padded_arm(case)
    padded_latent_err, padded_out_err = (
        _rel(padded_latent, ref_latent),
        _rel(padded_out, ref_out),
    )
    print(
        f"rows {rows} {kind} T {core.tokens}: latent rel-L2 max split {latent_err.max():.2e} / padded "
        f"{padded_latent_err.max():.2e}; output split {out_err.max():.2e} / padded {padded_out_err.max():.2e}"
    )
    assert float(latent_err.max()) <= 0.01
    assert float(out_err.max()) <= 0.01
    assert float(out_err.max()) <= 1.25 * float(padded_out_err.max()) + 1e-4
    dead = ~(case.req_lengths > 0).repeat_interleave(case.q)
    assert bool((out[dead] == 0).all()) and bool((padded_out[dead] == 0).all()), (
        "empty requests must output 0"
    )

    _poison(core.partial, core.stats, out)
    run()
    torch.cuda.synchronize()
    for a, b in zip(first, (core.partial, core.stats, out)):
        assert _same(a, b), "run to run"


@needs_gpu
@pytest.mark.parametrize("rows", (8, 40))
def test_graph_replay_equals_eager(rows):
    case = Case(rows, "short", seed=7000 + rows)
    core, out, run = split_arm(case)
    run()
    torch.cuda.synchronize()
    want = out.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        run()
    for _ in range(3):
        _poison(core.partial, core.stats, out)
        graph.replay()
        torch.cuda.synchronize()
        assert _same(out, want), "graph replay differs from eager"


# ---- the first-launch stream check ----


def _core_inputs(seed):
    M, _ = _modules()
    case = Case(8, "full", seed)
    core = M.SparseMla6(
        torch.device("cuda", torch.cuda.current_device()), 8, heads=HEADS
    )
    return core, (case.query, case.kv, case.selected, case.lengths, (BMM1, BMM2))


def _reset():
    _modules()[0]._STREAM_CHECKED.clear()


def _assert_poison(core, what):
    torch.cuda.synchronize()
    assert bool(torch.isnan(core.partial).all()) and bool(
        torch.isnan(core.stats).all()
    ), f"{what}: core wrote"


class _ForeignStream:
    """Hand the binding tvm_ffi tensors, so tvm-ffi sees no torch tensor and keeps its own env stream."""

    def __init__(self, module):
        self.module = module

    @staticmethod
    def _conv(args):
        import tvm_ffi

        return [
            tvm_ffi.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args
        ]

    def run(self, *args):
        return self.module.run(*self._conv(args))

    def run_checked(self, *args):
        return self.module.run_checked(*self._conv(args))


@needs_gpu
def test_checked_launch_bitwise():
    M, _ = _modules()
    core, inp = _core_inputs(1301)
    side = torch.cuda.Stream()
    _reset()
    _poison(core.partial, core.stats)
    with torch.cuda.stream(side):
        core.run(*inp)  # the first launch on this device: run_checked
    torch.cuda.synchronize()
    assert len(M._STREAM_CHECKED) == 1, "the first launch did not record a passed check"
    got = (core.partial.clone(), core.stats.clone())
    _poison(core.partial, core.stats)
    with torch.cuda.stream(side):
        core.run(*inp)  # checked already: run()
    torch.cuda.synchronize()
    assert _same(got[0], core.partial) and _same(got[1], core.stats), (
        "checked launch differs from run()"
    )


@needs_gpu
def test_other_stream_trips():
    M, _ = _modules()
    core, inp = _core_inputs(1302)
    fold, other = torch.cuda.Stream(), torch.cuda.Stream()
    _reset()
    for attempt in range(
        2
    ):  # fail closed every time: a refused check must not mark the key
        _poison(core.partial, core.stats)
        with (
            torch.cuda.stream(other),
            pytest.raises(Exception, match="sparse MLA stream check"),
        ):
            core.run(*inp, stream=fold.cuda_stream)
        _assert_poison(core, f"attempt {attempt}")
    assert not M._STREAM_CHECKED, "a refused check marked its key"


@needs_gpu
def test_tvmffi_stream_trips():
    core, inp = _core_inputs(1303)
    core.module = _ForeignStream(core.module)
    side = (
        torch.cuda.Stream()
    )  # not the legacy default stream (tvm-ffi's NULL env stream would match it)
    _reset()
    _poison(core.partial, core.stats)
    with (
        torch.cuda.stream(side),
        pytest.raises(Exception, match="sparse MLA stream check"),
    ):
        core.run(*inp)
    _assert_poison(core, "foreign tvm-ffi stream")


@needs_gpu
def test_capture_rechecks():
    core, inp = _core_inputs(1304)
    side, other = torch.cuda.Stream(), torch.cuda.Stream()
    _reset()
    with torch.cuda.stream(side):
        core.run(*inp)  # eager: passes and marks this device
    torch.cuda.synchronize()
    ref = (core.partial.clone(), core.stats.clone())
    _poison(core.partial, core.stats)
    import warnings

    bad = torch.cuda.CUDAGraph()
    # The refused capture launches nothing, so torch warns that this graph is empty: expected, and asserted.
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(Exception, match="sparse MLA stream check"):
            with torch.cuda.graph(bad):
                core.run(
                    *inp, stream=other.cuda_stream
                )  # this capture's first launch names another dependent stream
    assert any("CUDA Graph is empty" in str(w.message) for w in seen), (
        "the refused capture recorded a launch"
    )
    _assert_poison(core, "refused capture")
    good = torch.cuda.CUDAGraph()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with torch.cuda.graph(good):
            core.run(
                *inp
            )  # checked again in this capture (dependent = the capture stream)
    assert not any("CUDA Graph is empty" in str(w.message) for w in seen), (
        "the accepted capture recorded nothing"
    )
    # the replay must overwrite poisoned buffers with the eager values: the accepted graph holds the core's launch
    _poison(core.partial, core.stats)
    good.replay()
    torch.cuda.synchronize()
    assert _same(ref[0], core.partial) and _same(ref[1], core.stats), (
        "replay differs from eager"
    )


# ---- PDL: both kernels read only after their waits ----

SPIN_NS = 100_000


def _late_copy_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def late_copy(SRC, DST, N, BLOCK: tl.constexpr, spin_ns: tl.constexpr):
        tl.extra.cuda.gdc_launch_dependents()  # SGLang's top-k shape: release the dependents, then write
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
        for start in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
            i = start + tl.arange(0, BLOCK)
            tl.store(DST + i, tl.load(SRC + i, i < N), i < N)

    return late_copy


@needs_gpu
def test_pdl_late_selection():
    """The selection lands 100 us after its writer released its dependents; the core (PDL) and the fold (PDL, the core
    triggers at entry) launch early and must still read the final selection and the final partials."""
    case = Case(8, "short", seed=4242)
    core, out, run = split_arm(case)
    run()
    torch.cuda.synchronize()
    want = out.clone()
    final = case.selected.clone()
    late_copy = _late_copy_kernel()

    def chain():
        case.selected.fill_(-1)  # stale: no slot
        _poison(core.partial, core.stats, out)
        n = final.numel()
        late_copy[(min(-(-n // 1024), 64),)](
            final.view(-1), case.selected.view(-1), n, BLOCK=1024, spin_ns=SPIN_NS
        )
        run()

    for attempt in range(3):
        chain()
        torch.cuda.synchronize()
        assert _same(out, want), f"eager attempt {attempt}"
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        chain()
    for attempt in range(3):
        graph.replay()
        torch.cuda.synchronize()
        assert _same(out, want), f"replay {attempt}"
