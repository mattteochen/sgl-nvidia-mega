# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the K3.1 sparse verify query front (QF): the packed in-projection's column layout (host packing order,
projection_storage.qf_columns at TP16 and TP8), the projection tactics of the QF pitches (same split K as the
[qkv-a | gate] pitches, so the shared columns stay bitwise), _enable_qf's applicability, and the fused index query's
index-K store: its DCP owner mapping (a Python reference of stock's rule, against the expressions in both CUDA
sources) and its pinned rounding recipe and page layout. No GPU, no torch, no SGLang import: the code under test is
loaded with ast."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import types
import unittest
from pathlib import Path

import __future__  # isort: skip

K31 = Path(__file__).resolve().parents[2] / "sgl_nvidia_mega" / "kimi_k31"
SGLANG = Path(importlib.util.find_spec("sglang").origin).parent
BINDING = SGLANG / "srt/kernel_plugins/nvidia/kimi_k31_verify_binding.py"
STOCK_STORE = SGLANG / "kernels/jit/csrc/dsa/fused_store_index_cache.cuh"
QF_BOUND = "check_mla_parts" in BINDING.read_text()
INDEX_Q = K31 / "sm103/dsa/index_q.cuh"


def _nodes(path, *names):
    tree = ast.parse(path.read_text())
    out = []
    for node in tree.body:
        targets = (
            [node.name]
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            else [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]
            + ([node.target.id] if isinstance(node, ast.AnnAssign) else [])
        )
        if any(t in names for t in targets):
            out.append(node)
    return out


def _exec(nodes, scope, name="module"):
    # the sources use postponed annotations (``X | None`` on Python 3.9 too)
    code = compile(
        ast.Module(body=nodes, type_ignores=[]),
        name,
        "exec",
        flags=__future__.annotations.compiler_flag,
    )
    exec(code, scope)
    return scope


def _storage():
    """kimi_k31/projection_storage (qf_columns, pitch, index_k_offset) over k3's mla layout, torch faked."""
    from dataclasses import dataclass  # noqa: F401  (used by the exec'd dataclasses)

    fake_torch = types.SimpleNamespace(bfloat16="bf16", dtype=object)
    k3 = _exec(
        _nodes(
            K31 / "k3/projection_storage.py",
            "_Part",
            "_Layout",
            "TOTAL_HEADS",
            "_TP_SIZES",
            "_QKV_A_ROWS",
            "_HEAD_DIM",
            "rank_heads",
            "mla_layout",
            "mla_pitch",
        ),
        # dataclasses look the class's module up in sys.modules: this one
        {
            "torch": fake_torch,
            "dataclass": dataclass,
            "Any": object,
            "__name__": __name__,
        },
    )
    return _exec(
        _nodes(
            K31 / "projection_storage.py",
            "_INDEX_K_ROWS",
            "_HEAD_GATE_ROWS",
            "index_k_offset",
            "pitch",
            "qf_columns",
        ),
        {"mla_pitch": k3["mla_pitch"], "rank_heads": k3["rank_heads"]},
    )


class PackedLayout(unittest.TestCase):
    def test_qf_columns_tp16_tp8(self):
        s = _storage()
        rank_heads = {16: 6, 8: 12}
        self.assertEqual(s["qf_columns"](rank_heads[16]), (2880, 3008, 3040))
        self.assertEqual(s["qf_columns"](rank_heads[8]), (3648, 3776, 3808))
        for heads in (
            rank_heads.values()
        ):  # decode's [qkv-a | gate | index-K] is unchanged and a prefix of QF's
            key, gate, pitch = s["qf_columns"](heads)
            self.assertEqual(
                (s["index_k_offset"](heads), s["pitch"](heads)), (key, gate)
            )
            self.assertEqual(
                key, 2112 + 128 * heads
            )  # the MLA gate stays at 2112 .. key

    @unittest.skipUnless(
        QF_BOUND, "SGLang binds no QF parts yet (sgl-project/sglang#53968)"
    )
    def test_host_packs_mla_then_wk_then_weights_proj(self):
        """The host's part order is what qf_columns assumes: q_a + kv_a (2112), MLA gate (128 heads), wk (128),
        weights_proj (32); and stock's merged [wk | weights_proj] alias is repointed into the packed rows.
        """
        tree = ast.parse(BINDING.read_text())
        parts = [
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "parts" for t in n.targets)
            and isinstance(n.value, ast.Tuple)
            and len(n.value.elts) == 4
        ]
        self.assertEqual(len(parts), 1)
        self.assertEqual(
            [ast.unparse(e) for e in parts[0].elts],
            [
                "m.fused_qkv_a_proj_with_mqa.weight",
                "m.g_proj.weight",
                "m.indexer.wk.weight",
                "m.indexer.weights_proj.weight",
            ],
        )
        alias = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and ast.unparse(n.targets[0]) == "m.indexer._wk_gate_weight"
        ]
        self.assertEqual(len(alias), 1)
        self.assertTrue(ast.unparse(alias[0].value).startswith("packed["))


def _tactics(capability):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(get_device_capability=lambda d: capability)
    )
    logger = types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
    return _exec(
        _nodes(
            K31 / "sm103/k3/gemm/projection.py",
            "GB300_TACTICS",
            "GB300_FALLBACK",
            "FALLBACK_MAX_ROWS",
            "_FALLBACK_LOGGED",
            "_gb300_tactic",
            "SM103_TP16_TACTICS",
            "SM103_TP8_TACTICS",
            "_SM103_TP16_LOGGED",
            "projection_tactic",
        ),
        {"torch": fake_torch, "logger": logger},
    )["projection_tactic"]


class QfTactics(unittest.TestCase):
    ROWS = (1, 5, 8, 10, 16, 24, 32, 40, 48, 56, 64, 128)

    def test_qf_pitches_keep_the_split_k_of_the_shared_columns(self):
        for capability in ((10, 3), (10, 0)):
            tactic = _tactics(capability)
            for qf, plain in ((3040, 2880), (3808, 3648)):
                for rows in self.ROWS:
                    with self.subTest(capability=capability, pitch=qf, rows=rows):
                        # the whole tactic, so also the split K (index 2), equals the [qkv-a | gate] pitch's
                        self.assertEqual(
                            tactic("mla", rows, 0, rows=qf),
                            tactic("mla", rows, 0, rows=plain),
                        )

    def test_sm103_entries(self):
        tactic = _tactics((10, 3))
        self.assertEqual(tactic("mla", 8, 0, rows=3040), (128, 8, 4, 6))
        self.assertEqual(tactic("mla", 24, 0, rows=3808), (64, 24, 2, 9))


def _enable_qf():
    s = _storage()
    return _exec(
        _nodes(K31 / "dsa/verify.py", "_enable_qf"),
        {"qf_columns": s["qf_columns"], "mla_pitch": lambda heads: 2112 + 128 * heads},
    )["_enable_qf"]


def _core(pitch, heads=6, widths=(5, 8, 16)):
    profiles = {
        r: types.SimpleNamespace(
            qf=None,
            fused_index=r <= 8,
            index_projection=types.SimpleNamespace(gate_col=None),
        )
        for r in widths
    }
    base = types.SimpleNamespace(heads=heads, pitches={r: pitch for r in widths})
    return types.SimpleNamespace(base=base, profiles=profiles)


class EnableQf(unittest.TestCase):
    KEY = types.SimpleNamespace(norm="w", bias="b", eps=1e-6)

    def test_on_every_profile_at_the_qf_pitch(self):
        for heads, pitch, key, gate in ((6, 3040, 2880, 3008), (12, 3808, 3648, 3776)):
            core = _core(pitch, heads)
            self.assertEqual(_enable_qf()(core, self.KEY), (True, None))
            for rows, profile in core.profiles.items():
                self.assertEqual(profile.qf, (key, gate, ("w", "b", 1e-6)))
                # the stock chain (wider rows) reads the gate columns; the fused kernel takes gate_col itself
                self.assertEqual(
                    profile.index_projection.gate_col, None if rows <= 8 else gate
                )

    def test_off_without_the_indexer_rows_and_refused_otherwise(self):
        core = _core(2880)
        on, why = _enable_qf()(core, self.KEY)
        self.assertFalse(on)
        self.assertEqual(
            why, "the host packed no indexer rows (wk | weights_proj) after them"
        )
        self.assertTrue(all(p.qf is None for p in core.profiles.values()))
        with self.assertRaises(ValueError):
            _enable_qf()(_core(3008), self.KEY)

    def test_build_logs_why_qf_is_off(self):
        """BuiltSparseVerify logs _enable_qf's reason in the QF-off line."""
        cls = next(
            c
            for c in ast.parse((K31 / "dsa/verify.py").read_text()).body
            if isinstance(c, ast.ClassDef) and c.name == "BuiltSparseVerify"
        )
        init = ast.unparse(
            next(n for n in cls.body if getattr(n, "name", "") == "__init__")
        )
        # ast.unparse renders the tuple target with or without parentheses depending on the Python version
        self.assertIn(
            "qf_off = _enable_qf(core, self.indexers[record.layer_id].weights)",
            init.replace("qf_off) =", "qf_off ="),
        )
        self.assertIn(
            "(pitch %d): %s; the index-K writer and the gate GEMM run', mla_pitch(heads), qf_off)",
            init,
        )


def _binding_check():
    return _exec(
        _nodes(BINDING, "_INDEXER_ROWS", "check_mla_parts"),
        {"torch": types.SimpleNamespace(bfloat16="bf16")},
    )["check_mla_parts"]


def _part(rows, dtype="bf16", cols=7168):
    return types.SimpleNamespace(dtype=dtype, shape=(rows, cols))


@unittest.skipUnless(
    QF_BOUND, "SGLang binds no QF parts yet (sgl-project/sglang#53968)"
)
class BindingParts(unittest.TestCase):
    """The host packs [q_a + kv_a | MLA gate | wk | weights_proj] only when the indexer rows are the 128 + 32 BF16
    rows of 7168 columns that qf_columns reads; anything else is refused at attach time.
    """

    def test_served_parts_pass(self):
        _binding_check()((_part(2112), _part(768), _part(128), _part(32)))

    def test_indexer_rows_are_checked(self):
        for wk, gate in ((64, 32), (128, 64), (32, 128)):
            with self.subTest(wk=wk, gate=gate):
                with self.assertRaisesRegex(ValueError, r"\(128, 32\) rows, got"):
                    _binding_check()((_part(2112), _part(768), _part(wk), _part(gate)))

    def test_dtype_and_columns_are_checked(self):
        for parts in (
            (_part(2112), _part(768), _part(128, dtype="fp8"), _part(32)),
            (_part(2112), _part(768), _part(128), _part(32, cols=4096)),
            (_part(2112, dtype="fp8"), _part(768), _part(128), _part(32)),
        ):
            with self.assertRaisesRegex(ValueError, "BF16 \\[rows, 7168\\]"):
                _binding_check()(parts)


@unittest.skipUnless(
    QF_BOUND, "SGLang binds no QF parts yet (sgl-project/sglang#53968)"
)
class HostIndexTopk(unittest.TestCase):
    def test_host_passes_the_index_top_k_as_the_eighth_mla_scalar(self):
        """verify_weights.WeightModel reads it as sc[7] (BuiltK31Verify.index_topk)."""
        tree = ast.parse(BINDING.read_text())
        scalars = [
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "sc" for t in n.targets)
            and isinstance(n.value, ast.Tuple)
            and len(n.value.elts) > 2
        ]
        self.assertEqual(len(scalars), 1)
        self.assertEqual(ast.unparse(scalars[0].elts[7]), "float(indexer.index_topk)")
        self.assertIn("index_topk=int(sc[7])", (K31 / "verify_weights.py").read_text())


def owner_row(slot, size, rank):
    """Reference of stock's DCP index-K store rule: the page row ``slot`` is stored at on ``rank``, or None (skip)."""
    if slot < 0:
        return None
    if size == 1:
        return slot
    return slot // size if slot % size == rank else None


def _c_ternary(expr):
    """A C expression ``cond ? a : b`` over slot / dcp_size / dcp_rank as a Python function (non-negative ints)."""
    cond, rest = expr.split("?")
    a, b = rest.split(":")

    def py(x):
        x = re.sub(r"\bp\.", "", x).replace("&&", " and ").replace("/", "//")
        return re.sub(r"IndicesT\((-?\d+)\)", r"\1", x).strip()

    src = f"lambda slot, dcp_size, dcp_rank: ({py(a)}) if ({py(cond)}) else ({py(b)})"
    return eval(src)  # noqa: S307  (a fixed expression from our own sources)


class DcpOwnerMapping(unittest.TestCase):
    def test_reference_each_slot_has_one_owner_and_distinct_rows(self):
        for size in (1, 8, 16):
            rows = {}
            for slot in range(-3, 40 * size):
                owners = [
                    r for r in range(size) if owner_row(slot, size, r) is not None
                ]
                self.assertEqual(owners, [] if slot < 0 else [slot % size])
                for r in owners:
                    row = owner_row(slot, size, r)
                    self.assertEqual(row, slot // size)
                    self.assertNotIn((r, row), rows)
                    rows[r, row] = slot

    def _ours(self):
        body = (
            INDEX_Q.read_text()
            .split("owned_slot(const Params& p, int64_t slot) {", 1)[1]
            .split("\n}\n", 1)[0]
        )
        self.assertIn("if (p.dcp_size <= 1) return slot;", body)
        product = body.split("#else", 1)[1].split("#endif", 1)[0]
        return _c_ternary(re.search(r"return (.*);", product).group(1))

    def _stock(self):
        text = STOCK_STORE.read_text()
        self.assertIn("if (dcp_size > 1) {", text)
        expr = (
            re.search(r"index = (\(index >= 0 .*?);\n", text)
            .group(1)
            .replace("index", "slot")
        )
        return _c_ternary(expr)

    def test_kernel_and_stock_expressions_match_the_reference(self):
        for name, rule in (("index_q.cuh", self._ours()), ("stock", self._stock())):
            for size in (2, 8, 16):
                for rank in range(size):
                    for slot in range(-2, 8 * size):
                        with self.subTest(source=name, size=size, rank=rank, slot=slot):
                            got = rule(slot, size, rank)
                            ref = owner_row(slot, size, rank)
                            self.assertEqual(got, -1 if ref is None else ref)


class StoreRecipePins(unittest.TestCase):
    """The kQF store keeps stock's rounding recipe and page layout; the non-QF query scale is not ue8m0."""

    def test_store_recipe_and_layout(self):
        text = INDEX_Q.read_text()
        store = text.split("void store_index_k(", 1)[1].split("\n}\n", 1)[0]
        for pin in (
            "const float scale = __fdiv_rn(fmaxf(1e-4f, amax), 448.0f);",  # IEEE division, as stock (no fast-math)
            "const float inv = __fdiv_rn(1.0f, scale);",
            "to_e4m3(fminf(fmaxf(v[j] * inv, -448.f), 448.f))",
            "v[j] = bf16_round(v[j] * rstd * p.kgamma[col] + p.kbeta[col]);",  # bf16(LN * gamma + beta), FP32 math
            "uint8_t* page = p.kcache + (slot >> 6) * static_cast<int64_t>(132 * 64);",
            "reinterpret_cast<uint32_t*>(page + off * 128)[lane] = packed;",
            "*reinterpret_cast<float*>(page + 128 * 64 + off * 4) = scale;",
            "if (slot < 0) return;",
        ):
            self.assertIn(pin, store)
        # stock's layout: values at offset * 128, the FP32 scale after the page's 64 x 128 codes
        stock = STOCK_STORE.read_text()
        self.assertIn("pointer::offset(page_ptr, offset * 128)", stock)
        self.assertIn("pointer::offset(page_ptr, 128 << kPageBits, offset * 4)", stock)
        self.assertIn("fmaxf(1e-4f, abs_max) / kFP8E4M3Max", stock)

    def test_non_qf_query_scale_unchanged(self):
        text = INDEX_Q.read_text()
        self.assertIn("s.scale[b] = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);", text)
        self.assertNotIn("ue8m0", text)
        self.assertNotIn("ex2.approx", text)


if __name__ == "__main__":
    sys.exit(unittest.main())
