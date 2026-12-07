# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of the K3.1 split sparse MLA core (kimi_k31/dsa/sparse_mla6.py / .cuh) and its fold (MlaValueFold):

- the tokens-per-split rule (tokens_per_split, read from sparse_mla6.py by AST, so no torch or SGLang import) at rows
  1-64 on several SM counts, with the residency of each instantiation from the shared-memory occupancy rule of
  knowledge/arch/hardware/REFERENCE.md (SMEM + 1 KB rounded up to 128 B, out of 233472 B per SM) applied to a mirror of
  sparse_mla6.cuh's Smem<T, W>;
- the split-merge algebra in float64: the core's per-split (m, l, U) and the fold's merge, written from the kernel
  comments, equal one softmax-weighted sum over the row's valid selected keys, also with empty splits, short rows,
  -1 / out-of-pool slots, an empty row and splits ending past the 2048 slots (80 / 96 tokens);
- the scratch views the binding checks (contiguous [rows, C, H, 512] / [rows, C, H, 2] leading-row slices), only where
  torch is installed.
No GPU."""

from __future__ import annotations

import ast
import math
import random
import unittest
from pathlib import Path

DSA = Path(__file__).resolve().parents[2] / "sgl_nvidia_mega" / "kimi_k31" / "dsa"
SM_SHARED = 233472  # REFERENCE.md, occupancy rules: shared memory per SM for CTAs
SM_THREADS = 2048


def _rule():
    """sparse_mla6.py's TOPK, WARPS, splits and tokens_per_split, executed alone."""
    tree = ast.parse((DSA / "sparse_mla6.py").read_text())
    keep = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in ("splits", "tokens_per_split"))
        or (
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") in ("TOPK", "WARPS") for t in n.targets)
        )
    ]
    scope = {}
    exec(
        compile(ast.Module(body=keep, type_ignores=[]), "sparse_mla6.py", "exec"), scope
    )
    return scope


RULE = _rule()
WARPS, splits, tokens_per_split = (
    RULE["WARPS"],
    RULE["splits"],
    RULE["tokens_per_split"],
)


def smem_bytes(tokens, warps):
    """sizeof(Smem<T, W>) of sparse_mla6.cuh: kv[T][592], q[8][592], p[8][2T + 16], slot[T] int32, max / sum [W][8]
    float (every member 4-byte aligned, no padding)."""
    pitch = 576 + 16
    return (
        tokens * pitch
        + 8 * pitch
        + 8 * (2 * tokens + 16)
        + 4 * tokens
        + 2 * warps * 8 * 4
    )


def resident_by_smem(tokens):
    """CTAs per SM by shared memory and threads (REFERENCE.md). The registers are not known on CPU; the product reads
    the occupancy calculator on the compiled kernel instead (Binding::resident)."""
    warps = WARPS[tokens]
    per_cta = -(-(smem_bytes(tokens, warps) + 1024) // 128) * 128
    return min(SM_SHARED // per_cta, SM_THREADS // (32 * warps))


RESIDENT = {t: resident_by_smem(t) for t in WARPS}


class TokensPerSplit(unittest.TestCase):
    def test_smem_mirror_matches_the_design_table(self):
        # p006-design.md section 1 (from the NV struct), and the CTAs per SM it derives
        self.assertEqual(
            {t: smem_bytes(t, WARPS[t]) for t in WARPS},
            {64: 44288, 80: 54144, 96: 64000, 128: 83456, 256: 161792},
        )
        self.assertEqual(RESIDENT, {64: 5, 80: 4, 96: 3, 128: 2, 256: 1})
        self.assertEqual(
            {t: splits(t) for t in WARPS}, {64: 32, 80: 26, 96: 22, 128: 16, 256: 8}
        )

    def test_eight_rows_on_152_sms_is_128_tokens(self):
        t = tokens_per_split(8, 152, RESIDENT)
        self.assertEqual(
            (t, splits(t), 8 * splits(t)), (128, 16, 128)
        )  # 128 CTAs, one per SM

    def test_table_at_152_sms(self):
        got = {rows: tokens_per_split(rows, 152, RESIDENT) for rows in range(1, 65)}
        self.assertEqual(
            [got[r] for r in (1, 4, 5, 6, 7, 9, 10, 19)],
            [64, 64, 80, 96, 128, 128, 256, 256],
        )
        # past 19 rows no T fits one CTA per SM; 20-23 rows still fit one wave with co-resident CTAs
        self.assertEqual([got[r] for r in (20, 21, 23)], [96, 80, 80])
        # from 24 rows nothing fits one wave: the fewest CTAs
        self.assertTrue(all(got[r] == 256 for r in range(24, 65)))

    def test_rule_properties(self):
        for sms in (152, 148, 160, 132, 80, 8):
            for rows in range(1, 65):
                t = tokens_per_split(rows, sms, RESIDENT)
                ctas = rows * splits(t)
                self.assertIn(t, WARPS)
                self.assertGreaterEqual(splits(t), 1)
                per_sm = [u for u in WARPS if rows * splits(u) <= sms]
                wave = [u for u in WARPS if rows * splits(u) <= sms * RESIDENT[u]]
                if per_sm:  # one CTA per SM: the most splits that still fit
                    self.assertLessEqual(ctas, sms)
                    self.assertEqual(t, min(per_sm))
                elif wave:  # one wave: the fewest CTAs per SM among the fitting sizes
                    self.assertLessEqual(ctas, sms * RESIDENT[t])
                    self.assertEqual(t, max(wave))
                else:
                    self.assertEqual(t, 256)

    def test_residency_comes_from_the_argument(self):
        # a size that cannot launch is never chosen; none launching raises
        no64 = {**RESIDENT, 64: 0}
        self.assertEqual(tokens_per_split(1, 152, no64), 80)
        with self.assertRaises(RuntimeError):
            tokens_per_split(8, 152, dict.fromkeys(WARPS, 0))
        # register-limited residency (one CTA per SM everywhere) moves the one-wave tier only
        ones = dict.fromkeys(WARPS, 1)
        self.assertEqual(tokens_per_split(8, 152, ones), 128)
        self.assertEqual(tokens_per_split(20, 152, ones), 256)


# ---- split-merge algebra (float64) ----

TOPK = RULE["TOPK"]


def _core_split(scores, values, valid, c, tokens):
    """One CTA of sparse_mla6.cuh for one head: (m, l, U) of split c, in base 2 (scores already x scale x log2 e)."""
    lo, hi = c * tokens, c * tokens + tokens
    idx = [j for j in range(lo, hi) if j < TOPK and valid[j]]
    m = max((scores[j] for j in idx), default=-math.inf)
    u = 0.0 if m == -math.inf else m
    p = {j: 2.0 ** (scores[j] - u) for j in idx}
    dim = len(values[0])
    return (
        m,
        sum(p.values()),
        [sum(p[j] * values[j][d] for j in idx) for d in range(dim)],
    )


def _fold(parts, bmm2):
    """MlaValueFold's merge for one (row, head): M = max m_c (0 when every split is empty), w_c = 2^(m_c - M),
    latent = sum w_c U_c / sum w_c l_c * bmm2, 0 when the weighted sum is 0."""
    top = max(m for m, _, _ in parts)
    if top == -math.inf:
        top = 0.0
    weights = [2.0 ** (m - top) for m, _, _ in parts]  # m = -inf -> 0
    total = sum(w * l for w, (_, l, _) in zip(weights, parts))
    dim = len(parts[0][2])
    acc = [sum(w * u[d] for w, (_, _, u) in zip(weights, parts)) for d in range(dim)]
    return [a / total * bmm2 if total > 0 else 0.0 for a in acc]


def _reference(scores, values, valid, bmm2):
    """One softmax-weighted sum over the valid keys (natural base: 2^s = e^(s ln 2))."""
    idx = [j for j in range(TOPK) if valid[j]]
    if not idx:
        return [0.0] * len(values[0])
    top = max(scores[j] for j in idx)
    w = {j: math.exp((scores[j] - top) * math.log(2.0)) for j in idx}
    total = sum(w.values())
    return [
        sum(w[j] * values[j][d] for j in idx) / total * bmm2
        for d in range(len(values[0]))
    ]


def _row(rng, length, num_slots, spread, holes=0, outside=0):
    """Scores, values and the validity rule of the core for one row: j < min(len, 2048), 0 <= slot < num_slots."""
    slots = [rng.randrange(num_slots) for _ in range(TOPK)]
    n = min(length, TOPK)
    for j in rng.sample(range(TOPK), holes):
        slots[j] = -1
    for j in rng.sample(range(TOPK), outside):
        slots[j] = num_slots + rng.randrange(5)
    valid = [j < n and 0 <= slots[j] < num_slots for j in range(TOPK)]
    scores = [rng.gauss(0.0, spread) for _ in range(TOPK)]
    values = [[rng.uniform(-2.0, 2.0) for _ in range(3)] for _ in range(TOPK)]
    return scores, values, valid


class SplitMergeAlgebra(unittest.TestCase):
    def _check(self, scores, values, valid, bmm2=0.75):
        want = _reference(scores, values, valid, bmm2)
        for tokens in WARPS:
            parts = [
                _core_split(scores, values, valid, c, tokens)
                for c in range(splits(tokens))
            ]
            got = _fold(parts, bmm2)
            for g, w in zip(got, want):
                self.assertFalse(math.isnan(g))
                self.assertAlmostEqual(
                    g, w, delta=1e-12 * max(1.0, abs(w)), msg=f"T={tokens}"
                )
            # a split without a valid key publishes (m, l) = (-inf, 0) and U = 0
            for m, l, u in parts:
                self.assertEqual(m == -math.inf, l == 0.0)
                if l == 0.0:
                    self.assertEqual(u, [0.0] * len(u))

    def test_full_rows(self):
        rng = random.Random(6)
        for spread in (
            1.0,
            8.0,
            200.0,
        ):  # 200: one split's scores 2^hundreds apart; the merge stays finite
            self._check(*_row(rng, 9000, 1 << 16, spread))

    def test_short_rows_holes_and_out_of_pool_slots(self):
        rng = random.Random(7)
        for length in (1, 3, 79, 80, 81, 100, 1000, 2047, 2048):
            self._check(*_row(rng, length, 1 << 16, 4.0, holes=37, outside=11))

    def test_empty_row_is_zero_without_nan(self):
        rng = random.Random(8)
        scores, values, _ = _row(rng, 0, 1 << 16, 1.0)
        self._check(scores, values, [False] * TOPK)
        self.assertEqual(_fold([(-math.inf, 0.0, [0.0] * 3)] * 16, 0.75), [0.0] * 3)

    def test_last_split_past_2048(self):
        # 26 x 80 = 2080 and 22 x 96 = 2112: the tail of the last split is no slot, the 2048th key still counts
        rng = random.Random(9)
        scores, values, valid = _row(rng, 9000, 1 << 16, 1.0)
        valid = [False] * (TOPK - 1) + [True]
        self._check(scores, values, valid)


try:
    import torch
except ImportError:  # the local CPU host runs the AST checks only
    torch = None


@unittest.skipIf(torch is None, "needs torch")
class ScratchViews(unittest.TestCase):
    def test_leading_row_slices_keep_the_bindings_strides(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("scratch", DSA / "scratch.py")
        scratch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scratch)
        shared = scratch.RowScratch("cpu", 64)
        for rows in (1, 5, 8, 16, 40, 64):
            for tokens in WARPS:
                c = splits(tokens)
                partial = shared.rows(
                    "sparse_mla6.partial", rows, (c, 6, 512), torch.float32
                )
                stats = shared.rows("sparse_mla6.stats", rows, (c, 6, 2), torch.float32)
                self.assertEqual(partial.shape, (rows, c, 6, 512))
                self.assertEqual(partial.stride(), (c * 6 * 512, 6 * 512, 512, 1))
                self.assertEqual(stats.stride(), (c * 6 * 2, 6 * 2, 2, 1))


if __name__ == "__main__":
    unittest.main()
