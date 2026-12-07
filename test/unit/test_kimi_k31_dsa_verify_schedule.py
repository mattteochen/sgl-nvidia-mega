# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of the K3.1 sparse verify schedule (PreparedSparseVerifyMla.run / index_query and
SparseVerifyIndexKey.run), with fake streams: the fused index query runs on main right after the in-projection, the MLA
query waits for the paged logits' enqueue without DCP, and under DCP the MLA query keeps its place ahead of the query
gather. Under the query front (QF) this step's index-K rows are stored before the selection's logits (inside the fused
index query on main at <= 8 rows, on the index stream ahead of the selection otherwise), the writer runs nothing on
sparse steps and nothing waits for the gate stream. On DCP1 the split sparse core (SparseMla6) runs after main joins
the index stream, with no padded query copy, and MlaValueFold gets its partials; the padded build and DCP keep their
cores. PreparedSparseVerifyMla.__init__ / prepare_cache build the split core and the fold only at <= 8 heads per
rank on DCP1. No GPU, no SGLang import."""

from __future__ import annotations

import ast
import contextlib
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "sgl_nvidia_mega" / "kimi_k31" / "dsa"


def _method(class_name, name):
    cls = next(
        c
        for c in ast.parse((ROOT / "verify.py").read_text()).body
        if isinstance(c, ast.ClassDef) and c.name == class_name
    )
    return next(n for n in cls.body if getattr(n, "name", "") == name)


def _run_method():
    return _method("PreparedSparseVerifyMla", "run")


def _without_index_wait(fn):
    """Mutation: ``run`` without its ``self.index_stream.wait_stream(main)`` statements."""

    class Drop(ast.NodeTransformer):
        def visit_Expr(self, node):
            text = ast.unparse(node)
            return None if text == "self.index_stream.wait_stream(main)" else node

    return ast.fix_missing_locations(Drop().visit(ast.parse(ast.unparse(fn)).body[0]))


def _compile(nodes, scope):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "verify.py", "exec"), scope)


class _Log:
    def __init__(self):
        self.events, self.current = [], "main"

    def add(self, what):
        self.events.append(f"{self.current}:{what}")


class _Stream:
    def __init__(self, log, name):
        self.log, self.name = log, name
        self.cuda_stream = f"raw-{name}"

    def wait_stream(self, other):
        self.log.events.append(f"{self.name}:wait {other.name}")

    def wait_event(self, event):
        self.log.events.append(f"{self.name}:wait {event.name}")


class _Event:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def record(self):
        self.log.add(f"record {self.name}")


class _SplitLocal:
    """dsa.split.LocalIndexer's join: the one-stream split step orders main after the forward's prepare."""

    def __init__(self, log):
        self.log = log

    def join(self, step, stream):
        self.log.events.append(f"{stream.name}:wait split prepare")


class _Rows:
    """Stands in for a tensor: slicing and view return itself, shape[0] is the row count."""

    def __init__(self, rows):
        self.shape = (rows, 4096)

    def __getitem__(self, _):
        return self

    def view(self, *_):
        return self


def _schedule(
    *,
    fused,
    dcp,
    early=False,
    qf=False,
    run_node=None,
    padded=False,
    calls=None,
    one_stream=False,
    split_step=False,
    prefetch_log=None,
):
    """``padded``: the trtllm-gen build (PreparedSparseVerifyMla(padded_core=True)); else DCP1 runs the split core.
    ``calls``: a dict that receives the split core's and the fold's arguments. ``one_stream``: the build admits the
    one-stream schedule (``one_stream_off`` is None); else it carries a cause. ``split_step``: a context-split step."""
    calls = {} if calls is None else calls
    log = _Log()
    main, index, gate = (_Stream(log, n) for n in ("main", "index", "gate"))

    @contextlib.contextmanager
    def on(stream):
        prev, log.current = log.current, stream.name
        try:
            yield
        finally:
            log.current = prev

    torch = types.SimpleNamespace(
        uint8="uint8",
        cuda=types.SimpleNamespace(current_stream=lambda device: main, stream=on),
    )
    scope = {
        "torch": torch,
        "cutlass": types.SimpleNamespace(Float32=lambda v: ("Float32", v)),
        "to_cute": lambda t, *a: ("cute", t, *a),
        "stream": lambda device: "s",
        "_QF_STOCK_CHAIN_LOGGED": [True],
        "_PREFETCH_LOGGED": [True],
        "store_index_k": lambda key, cache, slots, norm: log.add("index_k_store"),
    }
    _compile(
        [
            run_node or _run_method(),
            _method("PreparedSparseVerifyMla", "index_query"),
            _method("PreparedSparseVerifyMla", "attend"),
        ],
        scope,
    )
    run, index_query, attend = scope["run"], scope["index_query"], scope["attend"]
    qf_calls, prefetches = [], []

    def run_qf(
        projected, key_col, gate_col, slots, cache, norm, dcp_layout, prefetch=None
    ):
        qf_calls.append((key_col, gate_col, slots, norm, dcp_layout))
        prefetches.append(prefetch)
        log.add("index_query")
        log.add("index_k_store")  # inside the kernel, before it completes
        return None, None

    def selection_run(
        iq,
        gates,
        cache,
        table,
        step,
        collective_after=None,
        scored=None,
        release_at_entry=False,
    ):
        log.add("logits")
        if scored is not None:
            scored.record()
        if collective_after is not None:
            log.add(f"wait {collective_after.name}")
        log.add("topk releasing at entry" if release_at_entry else "topk")
        return (None, None) if dcp else "selected"

    rows = 8 if fused else 16
    base = types.SimpleNamespace(
        kernels={(rows, 1): (lambda *a: log.add("mla_query"), None, None, None)},
        views=tuple(f"view{i}" for i in range(7)),
        eps=None,
        device=0,
        query_views=(),
        query_scratch=_Rows(rows),
        stock_scales=(0.125, 0.75),
        heads=6,
    )
    step = types.SimpleNamespace(
        sparse=True,
        dcp_size=16 if dcp else 1,
        local_slots=None,
        causal_lengths="causal",
        split=split_step,
        score_contexts="contexts",
    )
    split_core = (
        not padded and not dcp
    )  # PreparedSparseVerifyMla: heads 6 <= 8 and DCP1

    def core6_run(query, cache, selected, lengths, scales, stream=None):
        calls["core"] = (query, selected, lengths, scales, stream)
        log.add("core")
        return "partial", "stats"

    def fold(*args):
        calls["fold"] = args
        log.add("fold")

    projection = types.SimpleNamespace(
        run=lambda hidden, projected: (log.add("index_query"), (None, None))[1],
        run_qf=run_qf,
        project_query=lambda projected: (log.add("index_query"), (None, None))[1],
    )
    core = types.SimpleNamespace(
        step=step,
        base=base,
        qf=(2880, 3008, "norm") if qf else None,
        dcp_size=step.dcp_size,
        dcp_rank=3 if dcp else 0,
        index_projection=projection,
        fused_index=fused,
        index_q_on_main=fused,
        hidden=None,
        index_stream=index,
        gate_stream=gate,
        # the rows-8 packed writer sets it; under QF nothing does (no writer GEMM)
        packed_index_gate=fused and not qf,
        selection=types.SimpleNamespace(
            run=selection_run, split=(_SplitLocal(log), "merge") if split_step else None
        ),
        one_stream_off=None if one_stream else "a cause",
        late_queries={(rows, 1): lambda *a: log.add("mla_query late")},
        _log_one_stream=lambda rows, split=False: None,
        index_cache=None,
        _q_gathered=_Event(log, "gathered"),
        _scored=_Event(log, "scored"),
        early_gather=lambda r: early,
        gather_query=lambda q, r: log.add("query_gather"),
        split_core=split_core,
        mla6=types.SimpleNamespace(run=core6_run) if split_core else None,
        mla=None
        if split_core
        else types.SimpleNamespace(
            prepare_query=lambda q: log.add("pad_copy"),
            run_core=lambda *a: log.add("core"),
            output=_Rows(rows),
        ),
        cp_mla=types.SimpleNamespace(
            run_core=lambda *a: (log.add("core"), (None, None))[1]
        ),
        merge_heads=lambda partial, lse: log.add("merge"),
        sparse_values={
            (rows, 1): fold if split_core else (lambda *a: log.add("value"))
        },
        cp_values={(rows, 1): lambda *a: log.add("value")},
    )
    core.index_query = types.MethodType(index_query, core)
    core.attend = types.MethodType(attend, core)
    core.query_scratch = base.query_scratch
    run(
        core,
        _Rows(rows),
        "out",
        cache=_Rows(rows),
        slots="slots",
        block_table="table",
        lengths="lengths",
    )
    if prefetch_log is not None:
        prefetch_log.extend(prefetches)
    if qf:
        return log.events, qf_calls
    return log.events


def _store_precedes_logits(ev):
    """The index-K store is ordered before the logits: on the index stream ahead of them, or on main ahead of the
    index stream's wait for main (which precedes the logits)."""
    store, logits = (
        ev.index(next(e for e in ev if e.endswith(":index_k_store"))),
        ev.index("index:logits"),
    )
    if ev[store].startswith("index:"):
        return store < logits
    waits = [
        i for i, e in enumerate(ev) if e == "index:wait main" and store < i < logits
    ]
    return bool(waits)


class K31IndexQueryOffWriter(unittest.TestCase):
    def test_dcp1_fused_index_query_on_main_and_mla_query_after_scoring(self):
        ev = _schedule(fused=True, dcp=False)
        self.assertEqual(
            ev[0], "main:index_query"
        )  # ahead of the index stream's wait: off the writer
        self.assertLess(ev.index("main:index_query"), ev.index("index:wait main"))
        self.assertEqual(
            [e for e in ev if e.startswith("index:")],
            ["index:wait main", "index:logits", "index:record scored", "index:topk"],
        )
        # the MLA query waits for the logits' enqueue and still precedes the core in main's program order
        self.assertLess(ev.index("main:wait scored"), ev.index("main:mla_query"))
        self.assertLess(ev.index("main:mla_query"), ev.index("main:wait index"))
        self.assertLess(ev.index("main:wait index"), ev.index("main:core"))

    def test_stock_chain_keeps_the_index_query_on_the_index_stream(self):
        ev = _schedule(fused=False, dcp=False)
        self.assertNotIn("main:index_query", ev)
        self.assertNotIn("index:record scored", ev)
        self.assertLess(ev.index("index:wait main"), ev.index("index:index_query"))
        self.assertLess(ev.index("main:mla_query"), ev.index("main:wait index"))

    def test_dcp_keeps_the_mla_query_ahead_of_the_query_gather(self):
        for early in (True, False):
            ev = _schedule(fused=True, dcp=True, early=early)
            self.assertEqual(ev[0], "main:index_query")
            self.assertNotIn("index:record scored", ev)
            self.assertNotIn("main:wait scored", ev)
            gather = "main:query_gather" if early else "index:query_gather"
            self.assertLess(ev.index("main:mla_query"), ev.index(gather))
            if (
                not early
            ):  # the index stream gathers only after waiting for main (the MLA query)
                self.assertLess(ev.index("index:topk"), ev.index(gather))


class K31QueryFrontSchedule(unittest.TestCase):
    def test_qf_fused_index_query_stores_index_k_on_main_before_the_logits(self):
        for dcp in (False, True):
            ev, calls = _schedule(fused=True, dcp=dcp, qf=True)
            self.assertEqual(ev[:2], ["main:index_query", "main:index_k_store"])
            self.assertTrue(_store_precedes_logits(ev))
            self.assertNotIn("index:wait gate", ev)  # the gate is a projection column
            # the global write slots, the QF columns and the DCP layout go to the kernel
            self.assertEqual(
                calls, [(2880, 3008, "slots", "norm", (16, 3) if dcp else (1, 0))]
            )
            if not dcp:
                self.assertEqual(
                    [e for e in ev if e.startswith("index:")],
                    [
                        "index:wait main",
                        "index:logits",
                        "index:record scored",
                        "index:topk",
                    ],
                )
                self.assertLess(
                    ev.index("main:wait scored"), ev.index("main:mla_query")
                )

    def test_qf_stock_chain_stores_index_k_on_the_index_stream_ahead_of_the_selection(
        self,
    ):
        for dcp in (False, True):
            ev, calls = _schedule(fused=False, dcp=dcp, qf=True)
            self.assertEqual(calls, [])
            self.assertNotIn("main:index_query", ev)
            self.assertNotIn("index:wait gate", ev)
            self.assertEqual(
                [e for e in ev if e.startswith("index:")][:4],
                [
                    "index:wait main",
                    "index:index_query",
                    "index:index_k_store",
                    "index:logits",
                ],
            )

    def test_without_qf_the_stock_chain_still_waits_for_the_gate_stream(self):
        ev = _schedule(fused=False, dcp=False)
        self.assertLess(ev.index("index:wait gate"), ev.index("index:logits"))
        self.assertNotIn("index:index_k_store", ev)

    def test_mutation_without_the_index_wait_breaks_the_store_order(self):
        node = _without_index_wait(_run_method())
        ev, _ = _schedule(fused=True, dcp=False, qf=True, run_node=node)
        self.assertFalse(_store_precedes_logits(ev))


class K31SplitSparseCoreSchedule(unittest.TestCase):
    def test_dcp1_runs_the_split_core_then_the_fold_without_the_pad_copy(self):
        for fused in (True, False):
            for qf in (False, True):
                calls = {}
                ev = _schedule(fused=fused, dcp=False, qf=qf, calls=calls)
                ev = ev[0] if qf else ev
                self.assertNotIn("main:pad_copy", ev)
                self.assertNotIn("main:value", ev)
                # the core after the join (top-k done), the fold right behind it, both on main
                self.assertEqual(ev[-3:], ["main:wait index", "main:core", "main:fold"])
                self.assertLess(ev.index("index:topk"), ev.index("main:wait index"))
                self.assertLess(ev.index("main:mla_query"), ev.index("main:core"))
                query, selected, lengths, scales, stream = calls["core"]
                self.assertEqual(
                    (selected, lengths, scales), ("selected", "causal", (0.125, 0.75))
                )
                self.assertIsInstance(query, _Rows)  # the MLA query rows, read in place
                self.assertEqual(
                    stream, "raw-main"
                )  # the fold's stream: the stream check compares it
                self.assertEqual(
                    calls["fold"],
                    (
                        ("cute", "partial", 16),
                        ("cute", "stats", 8),
                        "view4",  # W_UV
                        (
                            "cute",
                            calls["fold"][3][1],
                        ),  # the head-gate columns of the projection
                        ("cute", "lengths", 4),
                        ("Float32", 0.75),  # bmm2: the fold scales the merged latent
                        ("cute", "out"),
                        "s",
                    ),
                )

    def test_padded_build_keeps_the_pad_copy_ahead_of_the_join(self):
        for fused in (True, False):
            calls = {}
            ev = _schedule(fused=fused, dcp=False, padded=True, calls=calls)
            self.assertEqual(
                ev[-4:], ["main:pad_copy", "main:wait index", "main:core", "main:value"]
            )
            self.assertEqual(calls, {})

    def test_dcp_keeps_the_cp_core(self):
        for early in (True, False):
            calls = {}
            ev = _schedule(fused=True, dcp=True, early=early, calls=calls)
            self.assertNotIn("main:pad_copy", ev)
            self.assertEqual(
                ev[-4:], ["main:wait index", "main:core", "main:merge", "main:value"]
            )
            self.assertEqual(calls, {})


def _build(*, heads, dcp, padded=False, rows=16, topk=2048, deep_gemm="0.2.9"):
    """PreparedSparseVerifyMla.__init__ and prepare_cache with fakes; returns (core, the constructors called).
    ``topk``: the model's index top-k; the split core's compiled one is 2048 (CORE_TOPK). ``deep_gemm``: the
    installed DeepGEMM version the one-stream check reads."""
    built = []

    def record(name, result=None):
        def make(*args, **kwargs):
            built.append((name, args, kwargs))
            return result if result is not None else types.SimpleNamespace(name=name)

        return make

    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(Event=lambda: "event"))
    scope = {
        "__name__": "sgl_nvidia_mega.kimi_k31.dsa.verify",
        "__package__": "sgl_nvidia_mega.kimi_k31.dsa",
        "torch": torch,
        "CORE_TOPK": 2048,
        "VerifySelection": lambda device, rows, split=None, topk=None, scratch=None: (
            types.SimpleNamespace(rows=rows, topk=topk)
        ),
        "IndexProjection": lambda weights, rows, scratch=None: "stock index query",
        "SparseMla": record("SparseMla"),
        "SparseMla6": record("SparseMla6", types.SimpleNamespace(splits=22)),
        "CpSparseMla": record("CpSparseMla", types.SimpleNamespace(query=None)),
        "dcp_layout": lambda: (dcp, 0),
        "_index_stream": lambda device: "index",
        "_gate_stream": lambda device: "gate",
        "_direct_query_state": lambda group, device: None,
        "get_parallel": lambda: types.SimpleNamespace(dcp_group=None),
        "_fold_value": record("_fold_value", "fold"),
        "_split_scratch": lambda device, max_rows: ("shared split scratch", max_rows),
        "_padded_value": record("_padded_value", "padded value"),
        "layout": lambda w: "uv layout",
    }
    cls = next(
        c
        for c in ast.parse((ROOT / "verify.py").read_text()).body
        if isinstance(c, ast.ClassDef) and c.name == "PreparedSparseVerifyMla"
    )
    methods = [
        n
        for n in cls.body
        if getattr(n, "name", "") in ("__init__", "prepare_cache", "_one_stream_off")
    ]
    fakes = {"deep_gemm": types.SimpleNamespace(__version__=deep_gemm)}
    saved = {k: sys.modules.get(k) for k in fakes}
    sys.modules.update(fakes)
    scope["LOGITS_RELEASE_AT_EXIT"] = ("0.2.9",)
    _compile(
        [ast.fix_missing_locations(ast.ClassDef("Core", [], [], methods, []))], scope
    )
    base = types.SimpleNamespace(
        device=types.SimpleNamespace(index=0),
        heads=heads,
        kernels={(rows, 8): None, (8, 8): None},
        pitches={rows: 3072, 8: 3072},
        weights=(None,) * 4 + ("uv",),
        prepare_cache=lambda cache: None,
        late_query=record("late_query", "late query"),
    )
    scratch = types.SimpleNamespace(
        max_rows=64
    )  # the layer's RowScratch (widest profile)
    try:
        core = scope["Core"](
            base,
            "weights",
            rows,
            1 << 17,
            index_topk=topk,
            scratch=scratch,
            padded_core=padded,
        )
        core.prepare_cache("cache")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return core, built


class K31SplitSparseCoreBuild(unittest.TestCase):
    def test_six_heads_dcp1_builds_the_split_core_and_the_fold(self):
        core, built = _build(heads=6, dcp=1)
        self.assertTrue(core.split_core)
        self.assertIsNone(core.mla)
        self.assertEqual([b[0] for b in built], ["SparseMla6", "_fold_value"])
        # the partials come from the device-wide scratch shared by every MLA layer, at the widest profile's rows
        self.assertEqual(
            built[0][2], {"heads": 6, "scratch": ("shared split scratch", 64)}
        )
        # rows, heads, pitch, W_UV layout, device, q, the core's split count (the fold's compile key)
        self.assertEqual(built[1][1], (16, 6, 3072, "uv layout", 0, 8, 22))
        self.assertEqual(core.sparse_values, {(16, 8): "fold"})

    def test_eight_heads_is_the_widest_split_core(self):
        self.assertTrue(_build(heads=8, dcp=1)[0].split_core)
        self.assertTrue(_build(heads=1, dcp=1)[0].split_core)

    def test_tp8_dcp_and_the_padded_build_keep_trtllm_gen(self):
        for heads, dcp, padded in ((12, 1, False), (6, 16, False), (6, 1, True)):
            core, built = _build(heads=heads, dcp=dcp, padded=padded)
            names = [b[0] for b in built]
            self.assertFalse(core.split_core)
            self.assertIsNone(core.mla6)
            self.assertNotIn("SparseMla6", names)
            self.assertNotIn("_fold_value", names)
            self.assertIn("SparseMla", names)
            self.assertEqual(core.sparse_values, {(16, 8): "padded value"})
            self.assertEqual("CpSparseMla" in names, dcp > 1)


def _writer_run(qf, sparse=True):
    log = []
    scope = {"torch": None, "dcp_store_args": lambda: ()}
    _compile([_method("SparseVerifyIndexKey", "run")], scope)
    core = types.SimpleNamespace(
        step=types.SimpleNamespace(sparse=sparse),
        qf=(2880, 3008, "norm") if qf else None,
    )
    base = types.SimpleNamespace(run=lambda hidden, slots: log.append("dense_writer"))
    writer = types.SimpleNamespace(core=core, base=base, packed_weight=None)
    return scope["run"](writer, "hidden", "slots"), log


class K31QueryFrontWriter(unittest.TestCase):
    def test_writer_runs_nothing_on_qf_sparse_steps(self):
        # any stream, event or GEMM access would fail on torch=None
        self.assertEqual(_writer_run(qf=True), (None, []))

    def test_dense_qf_steps_run_no_writer_gemm(self):
        self.assertEqual(_writer_run(qf=True, sparse=False), (None, []))

    def test_dense_steps_without_qf_keep_the_dense_writer(self):
        self.assertEqual(_writer_run(qf=False, sparse=False)[1], ["dense_writer"])

    def test_dense_qf_step_stores_from_the_projection_beside_the_dense_mla(self):
        log = []
        names = {"main": None, "index": None}

        class S:
            def __init__(self, n):
                self.n = n

            def wait_stream(self, other):
                log.append(f"{self.n}:wait {other.n}")

        main, index = S("main"), S("index")
        cur = ["main"]

        @contextlib.contextmanager
        def on(stream):
            cur.append(stream.n)
            yield
            cur.pop()

        torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(current_stream=lambda d: main, stream=on)
        )
        scope = {
            "torch": torch,
            "store_index_k": lambda key, cache, slots, norm: log.append(
                f"{cur[-1]}:store {key} {cache} {slots} {norm}"
            ),
        }
        _compile([_method("PreparedSparseVerifyMla", "run")], scope)

        class P:
            device = 0

            def __getitem__(self, item):
                return f"projected[{item[1].start}:{item[1].stop}]"

        core = types.SimpleNamespace(
            step=types.SimpleNamespace(sparse=False),
            qf=(2880, 3008, "norm"),
            index_stream=index,
            index_cache="cache",
            base=types.SimpleNamespace(
                run=lambda *a, **k: (log.append(f"{cur[-1]}:dense core"), "out")[1]
            ),
        )
        out = scope["run"](
            core, P(), "out", cache="kv", slots="slots", block_table=None, lengths=None
        )
        self.assertEqual(out, "out")
        self.assertEqual(
            log,
            [
                "index:wait main",
                "index:store projected[2880:3008] cache slots norm",
                "main:dense core",
                "main:wait index",
            ],
        )


class K31PaddedCoreBuild(unittest.TestCase):
    """The padded build is trtllm-gen's 16-head core; the product build the split core + fold."""

    def test_padded_and_product_builds(self):
        _, built_off = _build(heads=6, dcp=1, padded=True)
        _, built_on = _build(heads=6, dcp=1, padded=False)
        self.assertEqual([b[0] for b in built_on], ["SparseMla6", "_fold_value"])
        self.assertNotIn("SparseMla6", [b[0] for b in built_off])


class K31IndexTopk(unittest.TestCase):
    """The model's index top-k sizes the selection and the trtllm-gen cores; the split core (compiled for 2048) runs
    only at that top-k, and every cause of the padded-core fallback is named."""

    def test_selection_and_trtllm_gen_cores_take_the_model_top_k(self):
        for topk in (2048, 1024):
            core, _ = _build(heads=6, dcp=1, topk=topk)
            self.assertEqual(core.selection.topk, topk)
        for heads, dcp in ((12, 1), (6, 16)):
            _, built = _build(heads=heads, dcp=dcp, topk=1024)
            kwargs = {name: kw for name, _, kw in built}
            self.assertEqual(kwargs["SparseMla"]["top_k"], 1024)
            if dcp > 1:
                self.assertEqual(kwargs["CpSparseMla"]["top_k"], 1024)

    def test_selection_buffer_is_top_k_wide(self):
        buffers = []
        scope = {
            "torch": types.SimpleNamespace(int32="int32"),
            "row_buffer": lambda scratch, name, rows, shape, dtype, device: (
                buffers.append((name, rows, shape))
            ),
        }
        _compile([_method("VerifySelection", "__init__")], scope)
        selection = types.SimpleNamespace()
        scope["__init__"](selection, "device", 16, topk=1024)
        self.assertEqual(buffers, [("selection.selected", 16, (1024,))])
        self.assertEqual(selection.topk, 1024)

    def test_split_core_only_at_its_compiled_top_k(self):
        core, _ = _build(heads=6, dcp=1, topk=2048)
        self.assertTrue(core.split_core)
        self.assertIsNone(core.padded_reason)
        core, built = _build(heads=6, dcp=1, topk=1024)
        self.assertFalse(core.split_core)
        self.assertNotIn("SparseMla6", [b[0] for b in built])
        self.assertEqual(
            core.padded_reason, "index top-k 1024 != the split core's compiled 2048"
        )

    def test_each_padded_core_reason(self):
        cases = {
            (6, 1, True, 2048): "the padded core was requested",
            (12, 1, False, 2048): "12 heads per rank > 8 (the split core's MMA n = 8)",
            (6, 16, False, 2048): "DCP16 (the core is CpSparseMla)",
            (6, 1, False, 4096): "index top-k 4096 != the split core's compiled 2048",
        }
        for (heads, dcp, padded, topk), reason in cases.items():
            with self.subTest(reason=reason):
                core, _ = _build(heads=heads, dcp=dcp, padded=padded, topk=topk)
                self.assertFalse(core.split_core)
                self.assertEqual(core.padded_reason, reason)

    def test_every_applicable_reason_is_named(self):
        core, _ = _build(heads=12, dcp=16, padded=True, topk=1024)
        self.assertEqual(
            core.padded_reason,
            "the padded core was requested; 12 heads per rank > 8 (the split core's MMA n = 8); "
            "DCP16 (the core is CpSparseMla); index top-k 1024 != the split core's compiled 2048",
        )

    def test_dcp_selection_merges_the_model_top_k(self):
        import sys
        from unittest import mock

        calls = []
        names = (
            "sglang",
            "sglang.srt",
            "sglang.srt.layers",
            "sglang.srt.layers.attention",
            "sglang.srt.layers.attention.dsa",
        )
        stubs = {n: types.ModuleType(n) for n in names}
        sharded = types.ModuleType("sglang.srt.layers.attention.dsa.dsa_dcp_sharded")
        sharded.dcp_global_topk = lambda *a: calls.append(a) or "slots"
        sharded.dcp_localize_compact = lambda slots: ("local", slots)
        stubs[sharded.__name__] = sharded
        scope = {}
        _compile([_method("VerifySelection", "select_dcp")], scope)
        selection = types.SimpleNamespace(topk=1024, row_table=lambda table, q: "rows")
        step = types.SimpleNamespace(
            local_contexts=types.SimpleNamespace(view=lambda *a: "contexts"),
            causal_lengths="causal",
            query_width=8,
            topk_plan="plan",
        )
        with mock.patch.dict(sys.modules, stubs):
            self.assertEqual(
                scope["select_dcp"](selection, "scores", "table", step),
                ("local", "slots"),
            )
        self.assertEqual(
            calls, [("scores", "contexts", "causal", "rows", 1024, 64, "plan")]
        )


def _split_build(*, topk, context=1 << 20, dcp=1, usable=True):
    """BuiltSparseVerify._build_split with stub modules: (result, info log lines)."""
    import sys
    from unittest import mock

    logs = []
    pkg = "sgl_nvidia_mega.kimi_k31"
    names = (pkg, pkg + ".dsa", "sglang", "sglang.srt", "sglang.srt.distributed")
    stubs = {n: types.ModuleType(n) for n in names}
    for module in stubs.values():
        module.__path__ = []
    split = types.ModuleType(pkg + ".dsa.split")
    split.SPLIT_MIN, split.TOPK = 320000, 2048
    split.LocalIndexer = lambda device, **kw: ("local", kw["requests"])

    class Merge:
        cand_k = 384  # the local candidates' width

        def __init__(self, group, rows):
            pass

        def usable(self, rows):
            return usable

    split.SplitMerge = Merge
    parallel = types.ModuleType("sglang.srt.distributed.parallel_state")
    parallel.get_tp_group = lambda: types.SimpleNamespace(
        world_size=16, rank_in_group=3
    )
    stubs.update({split.__name__: split, parallel.__name__: parallel})
    scope = {
        "__name__": pkg + ".dsa.verify",
        "__package__": pkg + ".dsa",
        "logger": types.SimpleNamespace(info=lambda msg, *a: logs.append(msg % a)),
        "dcp_layout": lambda: (dcp, 0),
    }
    _compile([_method("BuiltSparseVerify", "_build_split")], scope)
    built = types.SimpleNamespace(index_topk=topk, widths=(8, 16), query_width=8)
    with mock.patch.dict(sys.modules, stubs):
        return scope["_build_split"](built, "device", context), logs


class K31SplitIndexerTopk(unittest.TestCase):
    def test_context_split_off_at_another_top_k_with_its_reason(self):
        result, logs = _split_build(topk=1024)
        self.assertEqual(result, {})
        self.assertEqual(len(logs), 1)
        self.assertIn(
            "context split off: index top-k 1024 != the split indexer's 2048", logs[0]
        )

    def test_its_own_top_k_passes_to_the_next_checks(self):
        result, logs = _split_build(topk=2048, dcp=16)
        self.assertEqual(result, {})
        self.assertIn("context split off: DCP", logs[0])
        result, logs = _split_build(topk=2048)
        self.assertEqual(sorted(result), [8, 16])
        self.assertIn("context split armed", logs[0])


def _verify_logs(active):
    """BuiltSparseVerify.run_verify over a fake base: the info log lines of one sparse DCP1 step."""
    logs = []

    class Base:
        def run_verify(self, embeddings, view):
            return "result"

    class Step:
        sparse, dcp_size, dcp_rank, split, batch_requests, query_width = (
            1,
            1,
            0,
            0,
            2,
            8,
        )

        def validate(self):
            pass

    scope = {
        "Base": Base,
        "SparseVerifyStep": Step,
        "logger": types.SimpleNamespace(info=lambda msg, *a: logs.append(msg % a)),
    }
    node = ast.ClassDef(
        "Built",
        [ast.Name("Base", ast.Load())],
        [],
        [_method("BuiltSparseVerify", "run_verify")],
        [],
    )
    _compile([ast.fix_missing_locations(node)], scope)
    built = scope["Built"]()
    built.sparse_cores = {3: types.SimpleNamespace(active=active)}
    built.split, built.qf = None, True
    built._fused_logged, built._dcp_logged, built._core_logged = set(), set(), set()
    built.run_verify("embeddings", Step())
    return logs


class K31PaddedCoreLog(unittest.TestCase):
    def test_padded_core_log_names_its_cause(self):
        core, _ = _build(heads=12, dcp=1)
        core.fused_index = False
        logs = _verify_logs(core)
        self.assertEqual(
            logs,
            [
                "NVIDIA megakernel: sparse verify core: trtllm-gen 16-head padded core + MlaValue "
                "(12 heads per rank > 8 (the split core's MMA n = 8)) Breq=2 Q=8"
            ],
        )

    def test_split_core_log_unchanged(self):
        active = types.SimpleNamespace(
            split_core=True,
            fused_index=False,
            mla6=types.SimpleNamespace(heads=6, tokens=128, splits=16),
        )
        logs = _verify_logs(active)
        self.assertEqual(len(logs), 1)
        self.assertIn("split MLA core (6 heads, 128 tokens x 16 splits)", logs[0])


def _verify_spec_init(index_topks):
    """BuiltK31Verify.__init__ with fakes over MLA layers whose indexers carry ``index_topks``."""
    import sys
    from unittest import mock

    pkg = "sgl_nvidia_mega.kimi_k31"
    stubs = {n: types.ModuleType(n) for n in (pkg,)}
    stubs[pkg].__path__ = []
    weights_module = types.ModuleType(pkg + ".verify_weights")
    weights_module.WeightModel = lambda weights: types.SimpleNamespace(packed=[None])
    stubs[weights_module.__name__] = weights_module
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    def indexer(topk):
        norm = types.SimpleNamespace(weight=None, bias=None, variance_epsilon=1e-6)
        return types.SimpleNamespace(
            skip_rope=True,
            apply_hadamard=False,
            index_topk=topk,
            wk=types.SimpleNamespace(weight=None),
            k_norm=norm,
        )

    layers = [
        types.SimpleNamespace(
            layer_idx=i,
            self_attn=types.SimpleNamespace(q_b_proj=None, indexer=indexer(k)),
        )
        for i, k in enumerate(index_topks)
    ]
    layers.append(
        types.SimpleNamespace(layer_idx=len(layers), self_attn=types.SimpleNamespace())
    )  # a KDA layer
    scope = {
        "__name__": pkg + ".verify_spec",
        "__package__": pkg,
        "logger": types.SimpleNamespace(info=lambda *a: None),
        "supported_query_width": lambda q: True,
        "verify_keys": lambda q, batches: ((1, 8, 8),),
        "build_resources": lambda model, **kw: types.SimpleNamespace(layers=layers),
        "_cuda_memory": lambda: {},
        "_deadline_ns": lambda s: 0,
        "PreparedVerifyIndexKey": lambda weights: "index key",
        "IndexKeyWeights": lambda *a: a,
        "K31VerifyExecutor": lambda *a, **kw: "executor",
        "cute_cache": types.SimpleNamespace(
            finish_build=lambda *a: None
        ),  # the CuTe compile cache's build line
    }
    tree = ast.parse((ROOT.parent / "verify_spec.py").read_text())
    cls = next(
        c
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "BuiltK31Verify"
    )
    init = next(n for n in cls.body if getattr(n, "name", "") == "__init__")
    _compile(
        [ast.fix_missing_locations(ast.ClassDef("Built", [], [], [init], []))], scope
    )
    mla = types.SimpleNamespace(
        attention_kind=0, attention=(types.SimpleNamespace(shape=(3040, 7168)),)
    )
    weights = types.SimpleNamespace(
        query_width=8, request_batches=(1,), layers=[mla], context_length=1 << 17
    )
    with mock.patch.dict(sys.modules, stubs):
        return scope["Built"](weights, 60.0)


class K31VerifySpecIndexTopk(unittest.TestCase):
    def test_one_index_top_k_across_the_mla_layers(self):
        self.assertEqual(_verify_spec_init([2048, 2048, 2048]).index_topk, 2048)
        self.assertEqual(_verify_spec_init([1024]).index_topk, 1024)

    def test_differing_top_k_is_refused(self):
        with self.assertRaisesRegex(
            ValueError, r"MLA indexers differ in index top-k: \[1024, 2048\]"
        ):
            _verify_spec_init([2048, 1024])

    def test_weight_model_reads_the_top_k_from_the_host_scalars(self):
        source = (ROOT.parent / "verify_weights.py").read_text()
        scope = {}
        exec(compile(source, "verify_weights.py", "exec"), scope)
        t = None
        mla = types.SimpleNamespace(
            layer_id=0, attention_kind=0, is_moe=0, attention=(t,) * 10,
            attention_scalars=(1e-6, 1e-6, 0.1, 1.0, 1.0, 1.0, 1e-6, 2048.0),
            feed_forward=(t, t), feed_forward_scalars=(), residual=(t,) * 6, residual_eps=(1e-6,) * 4,
            previous_blocks=0, writes_block=0,
        )  # fmt: skip
        kda = types.SimpleNamespace(**{**vars(mla), "attention_kind": 1, "attention": (t,) * 7,
                                       "attention_scalars": (0.0, 1e-6)})  # fmt: skip
        weights = types.SimpleNamespace(
            abi_version=1, layers=[mla] + [kda] * 92, full_attention_ids=(0,), linear_attention_ids=(), situ_beta=1.0,
            situ_linear_beta=1.0, rms_eps=1e-6, moe_renormalize=1, attn_res_block_size=8, final_weights=(t,) * 3,
            final_eps=(1e-6, 1e-6), embedding=t,
        )  # fmt: skip
        model = scope["WeightModel"](weights)
        self.assertEqual(model.model.layers[0].self_attn.indexer.index_topk, 2048)
        self.assertIsInstance(model.model.layers[0].self_attn.indexer.index_topk, int)


if __name__ == "__main__":
    unittest.main()


class K31OneStreamSchedule(unittest.TestCase):
    """At <= 8 rows under QF on DCP1 the whole sparse step runs on main, the top-k releasing at entry and
    the MLA query waiting late; a context-split step too (main joins the forward's split prepare, then the
    local logits, candidates and the merge releasing at entry); anything else keeps the two-stream schedule."""

    def test_one_stream_order_and_no_side_stream(self):
        calls = {}
        ev, _ = _schedule(fused=True, dcp=False, qf=True, one_stream=True, calls=calls)
        self.assertEqual(
            ev,
            [
                "main:index_query",
                "main:index_k_store",
                "main:logits",
                "main:topk releasing at entry",
                "main:mla_query late",
                "main:core",
                "main:fold",
            ],
        )
        self.assertEqual(calls["core"][1], "selected")
        self.assertEqual(calls["core"][4], "raw-main")
        self.assertEqual(calls["fold"][2], "view4")  # W_UV

    def test_padded_core_on_one_stream_copies_after_the_late_query(self):
        ev, _ = _schedule(fused=True, dcp=False, qf=True, one_stream=True, padded=True)
        self.assertEqual(
            ev[-4:], ["main:mla_query late", "main:pad_copy", "main:core", "main:value"]
        )
        self.assertFalse([e for e in ev if not e.startswith("main:")])

    def test_split_step_on_one_stream_joins_the_prepare_first(self):
        ev, _ = _schedule(
            fused=True, dcp=False, qf=True, one_stream=True, split_step=True
        )
        self.assertEqual(
            ev,
            [
                "main:index_query",
                "main:index_k_store",
                "main:wait split prepare",
                "main:logits",
                "main:topk releasing at entry",
                "main:mla_query late",
                "main:core",
                "main:fold",
            ],
        )

    def test_two_streams_without_qf_or_with_a_cause(self):
        for kwargs in (
            dict(qf=False, one_stream=True),
            dict(qf=True, one_stream=False),
            dict(qf=True, one_stream=False, split_step=True),
        ):
            ev = _schedule(fused=True, dcp=False, **kwargs)
            ev = ev[0] if kwargs["qf"] else ev
            self.assertIn("index:logits", ev, kwargs)
            self.assertIn("main:wait index", ev, kwargs)
            self.assertIn("main:mla_query", ev, kwargs)
            self.assertNotIn("main:mla_query late", ev, kwargs)
            self.assertNotIn("index:topk releasing at entry", ev, kwargs)


class K31IndexKPrefetch(unittest.TestCase):
    """The fused kQF index query gets the replicated logits' (page table, score contexts) to prefetch, on the
    replicated step only (DCP and the context-split step score only this rank's pages)."""

    def test_replicated_step_prefetches_the_logits_pages(self):
        for one_stream in (False, True):
            got = []
            _schedule(
                fused=True, dcp=False, qf=True, one_stream=one_stream, prefetch_log=got
            )
            self.assertEqual(got, [("table", "contexts")], one_stream)

    def test_no_prefetch_under_dcp_or_on_a_split_step(self):
        for kwargs in (
            dict(dcp=True),
            dict(dcp=False, one_stream=True, split_step=True),
        ):
            got = []
            _schedule(fused=True, qf=True, prefetch_log=got, **kwargs)
            self.assertEqual(got, [None], kwargs)


class K31OneStreamBuild(unittest.TestCase):
    def _build8(self, **kwargs):
        from unittest import mock

        pkg = "sgl_nvidia_mega.kimi_k31"
        stubs = {
            n: types.ModuleType(n)
            for n in (pkg, pkg + ".dsa", pkg + ".sm103", pkg + ".sm103.dsa")
        }
        for m in stubs.values():
            m.__path__ = []
        iq = types.ModuleType(pkg + ".sm103.dsa.index_q")
        iq.FusedIndexQuery = lambda weights, rows: "fused index query"
        stubs[iq.__name__] = iq
        with mock.patch.dict(sys.modules, stubs):
            return _build(rows=8, **kwargs)

    def test_admitted_at_8_rows_dcp1_builds_the_late_query(self):
        for heads in (6, 12):  # the split core and the padded core alike
            core, built = self._build8(heads=heads, dcp=1)
            self.assertIsNone(core.one_stream_off)
            self.assertIn(("late_query", (8,), {}), built)
            self.assertEqual(core.late_queries, {(8, 8): "late query"})

    def test_causes(self):
        cases = (
            (dict(heads=6, dcp=16), "DCP16"),
            (dict(heads=6, dcp=1, deep_gemm="0.3.0"), "deep_gemm 0.3.0"),
        )
        for kwargs, cause in cases:
            core, built = self._build8(**kwargs)
            self.assertIn(cause, core.one_stream_off)
            self.assertNotIn("late_query", [b[0] for b in built])
            self.assertEqual(core.late_queries, {})
        core, built = _build(
            heads=6, dcp=1, rows=16
        )  # the stock index chain is not on main
        self.assertIn("not on main", core.one_stream_off)
        self.assertNotIn("late_query", [b[0] for b in built])


class K31TopKTriggerAtEntry(unittest.TestCase):
    """Stock SGLang callers keep the top-k's default trigger; only the one-stream selection asks for the entry one."""

    SGLANG = ROOT.parents[3] / "sglang" / "python" / "sglang" / "kernels"

    def setUp(self):
        if not self.SGLANG.exists():
            self.skipTest("the SGLang tree is not beside sgl-nvidia-mega")

    def test_only_the_paged_entry_point_passes_it_and_it_defaults_off(self):
        tree = ast.parse((self.SGLANG / "ops/attention/dsv4/topk.py").read_text())
        funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        builder = funcs["_jit_topk_v2_module"]
        names = [a.arg for a in builder.args.args]
        self.assertEqual(
            ast.literal_eval(
                builder.args.defaults[names.index("trigger_at_entry") - len(names)]
            ),
            False,
        )
        paged = funcs["topk_transform_paged_v2"]
        kw = next(a for a in paged.args.kwonlyargs if a.arg == "trigger_at_entry")
        self.assertEqual(
            ast.literal_eval(paged.args.kw_defaults[paged.args.kwonlyargs.index(kw)]),
            False,
        )
        for name, fn in funcs.items():
            for call in ast.walk(fn):
                if (
                    isinstance(call, ast.Call)
                    and getattr(call.func, "id", "") == "_jit_topk_v2_module"
                ):
                    passed = [k.arg for k in call.keywords]
                    self.assertEqual(
                        "trigger_at_entry" in passed,
                        name == "topk_transform_paged_v2",
                        name,
                    )
        text = ast.unparse(builder)
        self.assertIn(
            "if trigger_at_entry:\n        extra_cuda_cflags.append('-DSGL_TOPK_TRIGGER_AT_ENTRY')",
            text,
        )
        # its own JIT module name, so the default module is never the entry one (or the reverse)
        self.assertIn("('_entry' if trigger_at_entry else '')", text)

    def test_kernel_trigger_is_compiled_only_under_the_define(self):
        src = (self.SGLANG / "jit/csrc/deepseek_v4/topk_v2.cuh").read_text()
        body = src[src.index("SGL_DEVICE void topk_entry_trigger()") :]
        body = body[: body.index("\n}\n")]
        self.assertIn(
            "#ifdef SGL_TOPK_TRIGGER_AT_ENTRY\n  device::PDLTriggerSecondary<kPDL>();\n#endif",
            body,
        )
        # its own inline namespace: the launchers' once-per-device init flags must not be shared with the default
        # module's (a GPU failure seen on GB300: cluster attributes missing after the default module initialised)
        impl = (
            self.SGLANG / "jit/include/sgl_kernel/deepseek_v4/topk_impl.cuh"
        ).read_text()
        self.assertIn(
            "#ifdef SGL_TOPK_TRIGGER_AT_ENTRY\n#define SGL_TOPK_MODE_NAMESPACE SGL_TOPK_CONCAT(SGL_TOPK_MODE_NAMESPACE_BASE, _entry)",
            impl,
        )
        # only the last kernel of a launch releases at entry; never the persistent cluster kernel (its dependent, the
        # level-3 main kernel, reads the scores of its non-pool rows without a wait)
        for kernel, called in (
            ("topk_main_kernel", True),
            ("topk_small_batch_cluster_kernel", True),
            ("topk_persistent_cluster_kernel", False),
        ):
            head = src[src.index(f"void {kernel}(") :]
            self.assertEqual(
                "topk_entry_trigger<kPDL>();" in head[: head.index("\n}\n")],
                called,
                kernel,
            )

    def test_only_the_one_stream_selection_releases_at_entry(self):
        text = ast.unparse(_run_method())
        self.assertEqual(text.count("release_at_entry=True"), 1)
        one = text[text.index("if self.one_stream_off is None") :]
        self.assertLess(
            one.index("release_at_entry=True"), one.index("self.late_queries[rows, q]")
        )
