# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""MLA value projection (W_UV) and sigmoid gate of the BF16 attention latent."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Uint32

from ..common.primitives import (
    alloc,
    asm,
    at,
    bf16x2,
    copy_g2s,
    div_rn,
    launch,
    load_words,
    mma_into,
    sigmoid,
    store_words,
    unpack_bf16,
    zeros,
)


class MlaValue:
    """W_UV and the sigmoid gate, [B, H, 512] BF16 latent -> [B, H*128]. One
    128-thread CTA per (32 outputs, head, 16 rows); warp w owns outputs
    8w..8w+7 over the whole latent (BF16 MMA, FP32 accumulation). W_UV must have a
    contiguous latent axis (the absorbed kv_b_proj view). Rows are tokens, ``q`` per
    request (``lengths`` per request). ``early_trigger``: release the PDL dependent at
    entry instead of after this grid's wait, so its pre-wait work (the o-proj's weight
    preload) overlaps the attention core; it still waits for this grid to complete."""

    def __init__(self, heads: int, batch: int, q: int = 1, early_trigger: bool = False):
        self.heads, self.batch, self.q = heads, batch, q
        self.early_trigger = early_trigger
        self.grid = (4, heads, (batch + 15) // 16)

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 128)

    @cute.kernel
    def kernel(self, args):
        latent, w_uv, gate, lengths, output = args
        rows = alloc(cutlass.utils.SmemAllocator(), BFloat16, (16, 544), 128)
        tid, _, _ = cute.arch.thread_idx()
        chunk, head, tile = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        t0, v = tile * 16, chunk * 32 + warp * 8 + group
        # B fragments: 8 latent values per 32-wide chunk; A uses the same permutation.
        wb = [
            load_words(at(w_uv, head, 32 * c + 8 * quarter, v), count=4)
            for c in range(16)
        ]
        if cutlass.const_expr(self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        for c in range(tid, 16 * 64, 128):
            r, j = c // 64, c % 64
            if t0 + r < self.batch:
                src = at(latent, t0 + r, head, j * 8)
                copy_g2s(rows.iterator + r * 544 + j * 8, src)
        cute.arch.cp_async_commit_group()
        col = head * 128 + chunk * 32 + warp * 8 + 2 * quarter
        gates = []
        for r in cutlass.range_constexpr(2):
            word = Uint32(0)
            if t0 + group + 8 * r < self.batch:
                word = load_words(
                    at(gate, t0 + group + 8 * r, col), count=1, mutable=True
                )[0]
            gates.append(unpack_bf16(word))
        if cutlass.const_expr(not self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        parts = zeros((2, 4), Float32)  # two accumulation chains
        for c in cutlass.range_constexpr(16):
            x, y = (
                load_words(
                    rows.iterator + r * 544 + 32 * c + 8 * quarter, count=4, shared=True
                )
                for r in (group, group + 8)
            )
            for s in cutlass.range_constexpr(2):
                a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                b = (wb[c][2 * s], wb[c][2 * s + 1])
                mma_into(parts[s, None], a, b, bf16=True)
        acc = [parts[0, k] + parts[1, k] for k in range(4)]
        for r in cutlass.range_constexpr(2):
            t = t0 + group + 8 * r
            if t < self.batch:
                # Padded rows may hold a NaN gate; keep inactive rows zero.
                lo, hi = Float32(0), Float32(0)
                if lengths[t // self.q] > 0:
                    lo, hi = (
                        Float32(BFloat16(acc[2 * r + e]))
                        * Float32(BFloat16(sigmoid(gates[r][e])))
                        for e in range(2)
                    )
                store_words(at(output, t, col), (bf16x2(lo, hi),))


@asm(Float32, pure=True)
def _ex2(x):
    """exp2 of the split merge weights: the attention softmax's ex2.approx.ftz (the stock cores' class)."""
    return "ex2.approx.ftz.f32 $0,$1;", "=f,f", (x,)


class MlaValueFold(MlaValue):
    """MlaValue fed by the sparse MLA core's split partials (kimi_k31/dsa/sparse_mla6.cuh; ported from NV #192 /
    NV value.py MlaValueFold): the split merge is folded into this kernel. One 128-thread CTA per (32 outputs, head,
    row); thread i first merges latent dims 4i..4i+3 of its (row, head) over the ``splits`` partials (FP32:
    M = max_c m_c, w_c = ex2(m_c - M), latent = bf16(sum_c w_c U_c / sum_c w_c l_c * out_scale)) into row 0 of the
    SMEM tile, then W_UV and the gate run exactly as MlaValue (rows 1-15 of the MMA tile are zero and never stored).
    Arguments: partial [B, splits, H, 512] FP32, stats [B, splits, H, 2] FP32, W_UV, gate, lengths, out_scale (bmm2),
    output [B, H*128].

    PDL: the prologue (W_UV fragments into registers, the zero SMEM rows) reads no predecessor output. Right after its
    griddepcontrol.wait the kernel runs fence.acq_rel.gpu and then releases its dependents (the o-projection,
    OprojFused), so their weight prologue overlaps the merge and W_UV, and the fence makes what this kernel's wait
    acquired visible to the o-projection's pre-wait reads (it prefetches the AttnRes prefix / blocks before its own
    wait; PTX ISA 9.7.15.14 / NV MLAVALUE_FOLD_EARLY=f). The dependents read this kernel's output only after their own
    wait; the trigger placement does not change any output bit."""

    def __init__(self, heads: int, batch: int, q: int, splits: int):
        super().__init__(heads, batch, q)
        self.splits = splits
        self.grid = (4, heads, batch)

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.grid, 128)

    @cute.kernel
    def kernel(self, args):
        partial, stats, w_uv, gate, lengths, out_scale, output = args
        rows = alloc(cutlass.utils.SmemAllocator(), BFloat16, (16, 544), 128)
        tid, _, _ = cute.arch.thread_idx()
        chunk, head, t = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        v = chunk * 32 + warp * 8 + group
        wb = [
            load_words(at(w_uv, head, 32 * c + 8 * quarter, v), count=4)
            for c in range(16)
        ]
        for c in range(tid, 15 * 68, 128):  # rows 1-15: zero (no predecessor data)
            store_words(rows.iterator + 544 + c * 8, (Uint32(0),) * 4, shared=True)
        cute.arch.griddepcontrol_wait()
        cute.arch.fence_acq_rel_gpu()
        cute.arch.griddepcontrol_launch_dependents()
        S = self.splits
        ms, ls, us = [], [], []
        for c in cutlass.range_constexpr(S):
            m, l = load_words(
                at(stats, t, c, head, 0),
                count=2,
                mutable=True,
                result_type=Float32,
                word_type="f32",
            )
            ms.append(m)
            ls.append(l)
        for c in cutlass.range_constexpr(S):
            us.append(
                load_words(
                    at(partial, t, c, head, 4 * tid),
                    count=4,
                    mutable=True,
                    result_type=Float32,
                    word_type="f32",
                )
            )
        top = ms[0]
        for c in cutlass.range_constexpr(1, S):
            top = max(top, ms[c])
        if top == Float32(-float("inf")):
            top = Float32(0)  # every split empty: all weights 0
        acc = zeros(4, Float32)
        total = Float32(0)
        for c in cutlass.range_constexpr(S):
            w = _ex2(ms[c] - top)
            total = total + w * ls[c]
            for k in cutlass.range_constexpr(4):
                acc[k] = acc[k] + w * us[c][k]
        vals = zeros(4, Float32)
        if total > Float32(0):
            for k in cutlass.range_constexpr(4):
                vals[k] = div_rn(acc[k], total) * out_scale
        words = (bf16x2(vals[0], vals[1]), bf16x2(vals[2], vals[3]))
        store_words(rows.iterator + 4 * tid, words, shared=True)
        col = head * 128 + chunk * 32 + warp * 8 + 2 * quarter
        word = Uint32(0)
        if group == 0:
            word = load_words(at(gate, t, col), count=1, mutable=True)[0]
        g0 = unpack_bf16(word)
        cute.arch.sync_threads()
        parts = zeros((2, 4), Float32)  # two accumulation chains
        for c in cutlass.range_constexpr(16):
            x, y = (
                load_words(
                    rows.iterator + r * 544 + 32 * c + 8 * quarter, count=4, shared=True
                )
                for r in (group, group + 8)
            )
            for s in cutlass.range_constexpr(2):
                a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                b = (wb[c][2 * s], wb[c][2 * s + 1])
                mma_into(parts[s, None], a, b, bf16=True)
        acc2 = [parts[0, k] + parts[1, k] for k in range(4)]
        if group == 0:
            # Padded rows may hold a NaN gate; keep inactive rows zero.
            lo, hi = Float32(0), Float32(0)
            n = load_words(
                at(lengths, t // self.q), count=1, mutable=True, result_type=Int32
            )[0]
            if n > 0:
                lo, hi = (
                    Float32(BFloat16(acc2[e])) * Float32(BFloat16(sigmoid(g0[e])))
                    for e in range(2)
                )
            store_words(at(output, t, col), (bf16x2(lo, hi),))
