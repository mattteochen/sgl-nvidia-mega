# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Draft attention core over a head-space window cache.

Today's draft core is absorbed MLA: the FP8 query carries W_UK (576 dims), the core reads
576-byte latent rows and W_UV runs after it. Here each ring slot also holds the head-space
rows the latent expands to, so the attention is plain multi-head attention and its output is
the [rows, heads * 128] value the o-projection hop reads (no W_UK, no W_UV, no LSE / fixup):

    hcache [rings, R, 64 + heads * 256] BF16: per request ring (``ring_ids`` [requests] int32, the
                                           request's req_pool_idx) and position p at row p % R
                                           (R >= window + q + 8): k_pe (64, roped, shared by the
                                           heads), then per head K_nope (128) | V (128)
    query  [tokens, heads, 192] BF16:      per head q_nope (128) | roped q_pe (64)
    value  [tokens, heads * 128] BF16:     softmax(scale * q . [K_nope | k_pe]) V

Layout per launch: one 8-CTA cluster per (head, request of ``q`` rows). Keys are the request's
sliding window as SGLang lists it (``indices`` [tokens, top_k] slots, ``counts`` [tokens]),
the same union as ``DraftMlaAttention``: row 0's list without its last entry (the
past keys, split in contiguous eighths over the CTAs) plus the block rows (row j's last
entry, CTA j % 8). QK^T and PV are BF16 ``mma`` with FP32 accumulation, P in BF16, exact
softmax per CTA; warp w's 16 value columns go to CTA w by DSMEM with this CTA's (max, sum),
and CTA c merges columns 16c.. and stores them. The past keys are gathered before the PDL
wait (earlier rounds wrote them); the query and the block rows after it.

Preconditions (raised at build): q <= 16 rows per request; DCP 1 (contiguous window lists).
"""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Uint32
from cutlass.cute.runtime import make_fake_stream

from ..k3.common.host import fake, prepare_shared_carveout
from ..k3.common.primitives import (
    alloc,
    asm,
    at,
    copy_g2s,
    fma,
    launch,
    ldmatrix,
    load_words,
    mma_into,
    pack_pair,
    push_float,
    store_words,
    view,
    wait,
    warp_sum,
    zeros,
)

NOPE, ROPE, VDIM = 128, 64, 128
QK = NOPE + ROPE  # 192
KROW = (
    QK + 8
)  # BF16 per shared key / query row (400 B: 4-byte reads and ldmatrix rows conflict-free)
VROW = VDIM + 8  # BF16 per shared value row (272 B)
LOG2E = 1.4426950408889634


LATENT, ROW = 512, 576  # the FP8 latent ring row: latent 512 | roped k_pe 64


@asm()
def fp8x4_f32(word):
    """The four E4M3 bytes of ``word`` (low byte first) as FP32."""
    code = (
        "{ .reg .b16 lo,hi; .reg .b32 a,b; .reg .f16 h0,h1,h2,h3; mov.b32 {lo,hi},$4; "
    )
    code += "cvt.rn.f16x2.e4m3x2 a,lo; cvt.rn.f16x2.e4m3x2 b,hi; mov.b32 {h0,h1},a; mov.b32 {h2,h3},b; "
    code += (
        "cvt.f32.f16 $0,h0; cvt.f32.f16 $1,h1; cvt.f32.f16 $2,h2; cvt.f32.f16 $3,h3; }"
    )
    return code, "=f,=f,=f,=f,r", (Uint32(word),), (Float32,) * 4


def head_row(heads):
    """BF16 elements per head-space cache slot."""
    return ROPE + heads * (NOPE + VDIM)


class DraftHeadCore:
    """Shapes, launch and the key-row copy shared by the head-space core (DraftHeadCoreR)."""

    def __init__(self, heads: int, q: int, top_k: int):
        if q > 16:
            raise ValueError(f"{q} rows per request: one 16-row MMA tile")
        self.heads, self.q, self.top_k = heads, q, top_k
        past = (max(top_k - 1, 0) + 7) // 8
        self.keys = (past + (q + 7) // 8 + 15) // 16 * 16
        self.s_cols, self.p_cols = self.keys + 4, self.keys + 8

    @cute.jit
    def __call__(self, *args):
        # args: query, hcache, indices, counts, value, scale, stream
        requests = args[0].shape[0] // self.q
        launch(self.kernel, args, (8, self.heads, requests), 256, 8)

    @cute.jit
    def copy_key(self, hcache, ring, row, head, krow, vrow, tid):
        """One slot's K (nope | pe) and V rows of ``head`` into shared memory, 16 B cp.async; threads
        0..39 of the calling group: 16 K_nope chunks, 8 k_pe chunks, 16 V chunks."""
        base = ROPE + head * (NOPE + VDIM)
        if tid < 16:
            copy_g2s(krow + 8 * tid, at(hcache, ring, row, base + 8 * tid))
        elif tid < 24:
            c = tid - 16
            copy_g2s(krow + NOPE + 8 * c, at(hcache, ring, row, 8 * c))
        elif tid < 40:
            c = tid - 24
            copy_g2s(vrow + 8 * c, at(hcache, ring, row, base + NOPE + 8 * c))


class DraftHeadFill:
    """Head-space rows of ring ``slots`` from their FP8 latent rows: per head K_nope | V =
    kv_b[h] (c * k_scale) (kv_b [heads, 256, 512]: W_UK rows, then W_UV^T rows; latent
    contiguous), k_pe = the roped FP8 k_pe * k_scale; slot < 0: skipped. Grid (heads, 4 output
    quarters, 16-row tiles), 256 threads: warp w computes outputs 64 quarter + 8 w .. + 7 of the
    tile's rows (BF16 m16n8k16 over the 512 latent columns, FP32 accumulation, one BF16
    rounding); the weights load before the PDL wait. Arguments: kv [latent slots, 576] uint8,
    kv_b, slots [rows] int64 (latent rows), dst [rows] int64 (rows of hcache viewed as
    [rings * R, head_row]), hcache, k_scale."""

    def __init__(self, heads: int):
        self.heads = heads

    @cute.jit
    def __call__(self, *args):
        tiles = (args[2].shape[0] + 15) // 16
        launch(self.kernel, args, (self.heads, 4, tiles), 256)

    @cute.kernel
    def kernel(self, args):
        kv, kv_b, slots, dsts, hcache, k_scale = args[0:6]
        tid, _, _ = cute.arch.thread_idx()
        head, quarter4, tile = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        rows = slots.shape[0]
        smem = cutlass.utils.SmemAllocator()
        cmem = alloc(smem, BFloat16, (16, LATENT + 8), 128)
        n = 64 * quarter4 + 8 * warp + group
        b = [
            (
                load_words(at(kv_b, head, n, 16 * ks + 2 * quarter), count=1)[0],
                load_words(at(kv_b, head, n, 16 * ks + 8 + 2 * quarter), count=1)[0],
            )
            for ks in range(LATENT // 16)
        ]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # c rows, dequantized: thread -> (row, 8 words of 4 bytes).
        cw = view(
            cmem.iterator, 0, Uint32, (16, (LATENT + 8) // 2), ((LATENT + 8) // 2, 1)
        )
        r = tid // 16
        row = tile * 16 + r
        slot = cutlass.Int64(-1)
        if row < rows:
            slot = cutlass.Int64(slots[row])
        for i in cutlass.range_constexpr(8):
            word_index = (tid % 16) * 8 + i  # 4-byte words 0..127 of the latent
            word = Uint32(0)  # four E4M3 zeros
            if slot >= 0:
                word = load_words(at(kv, slot, 4 * word_index), count=1, mutable=True)[
                    0
                ]
            v = fp8x4_f32(word)
            lo = pack_pair(v[0] * k_scale, v[1] * k_scale, policy=None)
            hi = pack_pair(v[2] * k_scale, v[3] * k_scale, policy=None)
            cw[r, 2 * word_index] = lo
            cw[r, 2 * word_index + 1] = hi
        cute.arch.sync_threads()
        acc = zeros((2, 4), Float32)
        for ks in cutlass.range_constexpr(LATENT // 16):
            a = ldmatrix(
                cmem.iterator + (lane % 16) * (LATENT + 8) + 16 * ks + 8 * (lane // 16)
            )
            mma_into(acc[ks % 2, None], a, b[ks], bf16=True)
        col = ROPE + head * (NOPE + VDIM) + 64 * quarter4 + 8 * warp + 2 * quarter
        for h in cutlass.range_constexpr(2):
            row = tile * 16 + group + 8 * h
            if row < rows:
                dst = cutlass.Int64(dsts[row])
                if (dst >= 0) & (cutlass.Int64(slots[row]) >= 0):
                    word = pack_pair(
                        acc[0, 2 * h] + acc[1, 2 * h],
                        acc[0, 2 * h + 1] + acc[1, 2 * h + 1],
                        policy=None,
                    )
                    store_words(at(hcache, dst, col), (word,))
        # k_pe (shared by the heads): head 0, quarter 0 writes it.
        if (head == 0) & (quarter4 == 0):
            for e in range(tid, 16 * (ROPE // 4), 256):
                rr, w4 = e // (ROPE // 4), e % (ROPE // 4)
                row = tile * 16 + rr
                if row < rows:
                    src, dst = cutlass.Int64(slots[row]), cutlass.Int64(dsts[row])
                    if (src >= 0) & (dst >= 0):
                        word = load_words(
                            at(kv, src, LATENT + 4 * w4), count=1, mutable=True
                        )[0]
                        v = fp8x4_f32(word)
                        lo = pack_pair(v[0] * k_scale, v[1] * k_scale, policy=None)
                        hi = pack_pair(v[2] * k_scale, v[3] * k_scale, policy=None)
                        store_words(at(hcache, dst, 4 * w4), (lo, hi))


@cache
def compile_head_fill(rows, heads, latent_slots, head_rows, device_index):
    """``DraftHeadFill`` of ``rows`` latent rows of a [latent_slots, 576] FP8 pool into a flattened
    [head_rows, head_row] cache."""
    kv = fake((latent_slots, ROW), (ROW, 1), torch.uint8)
    kv_b = fake((heads, NOPE + VDIM, LATENT), ((NOPE + VDIM) * LATENT, LATENT, 1))
    slots = fake((rows,), (1,), torch.int64, 8)
    dsts = fake((rows,), (1,), torch.int64, 8)
    hcache = fake((head_rows, head_row(heads)), (head_row(heads), 1))
    args = (kv, kv_b, slots, dsts, hcache, cutlass.Float32(1.0))
    with torch.accelerator.device_index(device_index):
        return cute.compile(DraftHeadFill(heads), *args, make_fake_stream())


FRESH = 8  # past rows refreshed in-launch: the aux may have rewritten them since the last round (commit <= 8)


class DraftHeadCoreR(DraftHeadCore):
    """``DraftHeadCore`` that also refreshes the head rows it cannot trust: the request's last FRESH past
    rows (the aux rewrote the committed ones since the last round) and its q block rows (written by the
    query kernel just before), up to 16 rows = one M tile. Union indices [P_old, c_0 - 1 + q), P_old =
    c_0 - 1 - min(FRESH, c_0 - 1); recompute row i (union P_old + i) belongs to CTA i % 8. Each CTA
    up-projects all 16 rows over its eighth of the latent (columns 64 part .. + 63: K_nope | V = kv_b[h] c,
    c = FP8 latent * k_scale, BF16 m16n8k16, weights in registers before the PDL wait) and sends row i's
    256 partial sums to CTA i % 8 by st.async; the owner sums the 8 partials (FP32, one BF16 rounding, as
    DraftHeadFill), adds k_pe, keeps the row as a key and writes it to ``hcache`` for later rounds.
    The older past keys [0, P_old) are read from ``hcache`` in eighths as before.
    Extra arguments after DraftHeadCore's: kv [latent slots, 576] uint8, kv_b [heads, 256, 512], k_scale."""

    def __init__(self, heads: int, q: int, top_k: int):
        super().__init__(heads, q, top_k)
        if q + FRESH > 16:
            raise ValueError(
                f"{q} block rows + {FRESH} refreshed rows exceed one 16-row tile"
            )

    @cute.jit
    def fresh(self, counts, r0, part):
        """(c_0, P_old, nf, kb, own): old past keys [0, P_old) in eighths (this CTA's [kb, kb + own))."""
        c0 = Int32(counts[r0])
        npast = c0 - 1
        nf = npast
        if nf > FRESH:
            nf = Int32(FRESH)
        p_old = npast - nf
        per = (p_old + 7) // 8
        kb = part * per
        own = p_old - kb
        if own > per:
            own = per
        if own < 0:
            own = Int32(0)
        return c0, p_old, nf, kb, own

    @cute.jit
    def recompute_slot(self, indices, counts, r0, p_old, nf, i):
        """Ring slot of recompute row i: a fresh past row of row 0's list, or block row i - nf's own entry."""
        slot = cutlass.Int64(-1)
        if i < nf:
            slot = cutlass.Int64(indices[r0, p_old + i])
        elif i < nf + self.q:
            j = i - nf
            slot = cutlass.Int64(indices[r0 + j, counts[r0 + j] - 1])
        return slot

    @cute.kernel
    def kernel(self, args):
        query, hcache, indices, counts, value, scale, positions, ring_ids = args[0:8]
        kv, kv_b, k_scale = args[8:11]
        tid, _, _ = cute.arch.thread_idx()
        part, head, request = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        q, K = self.q, self.keys
        r0 = request * q
        R = hcache.shape[1]
        ring = Int32(ring_ids[request])
        smem = cutlass.utils.SmemAllocator()
        kmem = alloc(smem, BFloat16, (K, KROW), 128)
        vmem = alloc(smem, BFloat16, (K, VROW), 128)
        qmem = alloc(smem, BFloat16, (16, KROW), 128)
        cmem = alloc(smem, BFloat16, (16, 64 + 8), 128)
        S = alloc(smem, Float32, (16, self.s_cols), 16)
        P = alloc(smem, BFloat16, (16, self.p_cols), 128)
        ml = alloc(smem, Float32, (16, 2), 16)
        cnt = alloc(smem, Int32, 16, 16)
        stage = alloc(smem, Float32, (8, q, 16), 16)
        stage_ml = alloc(smem, Float32, (8, q, 2), 16)
        stage_up = alloc(smem, Float32, (2, 8, NOPE + VDIM), 16)
        bars = smem.allocate(cutlass.Uint64, 2)
        if tid == 0:
            cute.arch.mbarrier_init(bars, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(bars, 8 * q * (16 + 2) * 4)
            cute.arch.mbarrier_init(bars + 1, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(bars + 1, 2 * 8 * (NOPE + VDIM) * 4)
            cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()  # peers push only after every barrier is armed
        # kv_b B fragments of outputs 32 warp + 8 nt + group, latent 64 part + 16 ks + 2 quarter (+ 8).
        wb = [
            [
                (
                    load_words(
                        at(
                            kv_b,
                            head,
                            32 * warp + 8 * nt + group,
                            64 * part + 16 * ks + 2 * quarter,
                        ),
                        count=1,
                    )[0],
                    load_words(
                        at(
                            kv_b,
                            head,
                            32 * warp + 8 * nt + group,
                            64 * part + 16 * ks + 8 + 2 * quarter,
                        ),
                        count=1,
                    )[0],
                )
                for ks in range(4)
            ]
            for nt in range(4)
        ]
        c0, p_old, nf, kb, own = self.fresh(counts, r0, part)
        nre = nf + q  # recompute rows
        pbase = Int32(positions[r0]) - (
            c0 - 1
        )  # position of union index 0 (contiguous window list)
        for e in range(tid // 64, own, 4):
            hrow = (pbase + kb + e) % R
            self.copy_key(
                hcache,
                ring,
                hrow,
                head,
                kmem.iterator + e * KROW,
                vmem.iterator + e * VROW,
                tid % 64,
            )
        cute.arch.cp_async_commit_group()
        mine = Int32(0)  # recompute rows this CTA owns: part, part + 8
        if part < nre:
            mine = Int32(1)
        if part + 8 < nre:
            mine = Int32(2)
        nloc = own + mine
        n16 = (nloc + 15) // 16 * 16
        qw = view(qmem.iterator, 0, Uint32, (16, KROW // 2), (KROW // 2, 1))
        kw = view(kmem.iterator, 0, Uint32, (K, KROW // 2), (KROW // 2, 1))
        vw = view(vmem.iterator, 0, Uint32, (K, VROW // 2), (VROW // 2, 1))
        cw = view(cmem.iterator, 0, Uint32, (16, 36), (36, 1))
        for e in range(tid, (16 - q) * (KROW // 2), 256):
            qw[q + e // (KROW // 2), e % (KROW // 2)] = Uint32(0)
        for e in range(tid, (n16 - nloc) * (KROW // 2), 256):
            kw[nloc + e // (KROW // 2), e % (KROW // 2)] = Uint32(0)
        for e in range(tid, (n16 - nloc) * (VROW // 2), 256):
            vw[nloc + e // (VROW // 2), e % (VROW // 2)] = Uint32(0)
        for e in range(tid, 16 * self.p_cols, 256):
            P[e // self.p_cols, e % self.p_cols] = BFloat16(0)
        cute.arch.griddepcontrol_wait()
        for e in range(tid, q * (QK // 8), 256):
            t, c = e // (QK // 8), e % (QK // 8)
            copy_g2s(qmem.iterator + t * KROW + 8 * c, at(query, r0 + t, head, 8 * c))
        cute.arch.cp_async_commit_group()
        if tid < q:
            cnt[tid] = Int32(counts[r0 + tid])
        # This CTA's latent eighth of the 16 recompute rows, dequantized (thread: row tid // 16, 4 bytes).
        ri, wi = tid // 16, tid % 16
        rslot = self.recompute_slot(indices, counts, r0, p_old, nf, ri)
        word = Uint32(0)
        if rslot >= 0:
            word = load_words(at(kv, rslot, 64 * part + 4 * wi), count=1, mutable=True)[
                0
            ]
        v = fp8x4_f32(word)
        cw[ri, 2 * wi] = pack_pair(v[0] * k_scale, v[1] * k_scale, policy=None)
        cw[ri, 2 * wi + 1] = pack_pair(v[2] * k_scale, v[3] * k_scale, policy=None)
        cute.arch.sync_threads()
        up = zeros((4, 4), Float32)
        for ks in cutlass.range_constexpr(4):
            a = ldmatrix(cmem.iterator + (lane % 16) * 72 + 16 * ks + 8 * (lane // 16))
            for nt in cutlass.range_constexpr(4):
                mma_into(up[nt, None], a, wb[nt][ks], bf16=True)
        cute.arch.cluster_wait()
        # Row i = group + 8 h -> CTA group (i % 8), slot h; columns 32 warp + 8 nt + 2 quarter.
        for h in cutlass.range_constexpr(2):
            for nt in cutlass.range_constexpr(4):
                push_float(
                    at(stage_up, h, part, 32 * warp + 8 * nt + 2 * quarter),
                    (up[nt, 2 * h], up[nt, 2 * h + 1]),
                    bars + 1,
                    group,
                )
        wait(bars + 1)
        # Owner: sum the 8 latent eighths of its rows i = part + 8 b (BF16 once), k_pe, keep + write back.
        for e in range(tid, 2 * (NOPE + VDIM) // 2, 256):
            b, n = e // ((NOPE + VDIM) // 2), 2 * (e % ((NOPE + VDIM) // 2))
            i = part + 8 * b
            if i < nre:
                s0, s1 = Float32(0), Float32(0)
                for src in cutlass.range_constexpr(8):
                    s0 += stage_up[b, src, n]
                    s1 += stage_up[b, src, n + 1]
                word = pack_pair(s0, s1, policy=None)
                row = own + b
                if n < NOPE:
                    kw[row, n // 2] = word
                else:
                    vw[row, (n - NOPE) // 2] = word
                store_words(
                    at(
                        hcache,
                        ring,
                        (pbase + p_old + i) % R,
                        ROPE + head * (NOPE + VDIM) + n,
                    ),
                    (word,),
                )
        for e in range(tid, 2 * (ROPE // 4), 256):
            b, w4 = e // (ROPE // 4), e % (ROPE // 4)
            i = part + 8 * b
            if i < nre:
                slot = self.recompute_slot(indices, counts, r0, p_old, nf, i)
                pe = load_words(at(kv, slot, LATENT + 4 * w4), count=1, mutable=True)[0]
                v4 = fp8x4_f32(pe)
                plo = pack_pair(v4[0] * k_scale, v4[1] * k_scale, policy=None)
                phi = pack_pair(v4[2] * k_scale, v4[3] * k_scale, policy=None)
                kw[own + b, (NOPE + 4 * w4) // 2] = plo
                kw[own + b, (NOPE + 4 * w4) // 2 + 1] = phi
                if head == 0:
                    store_words(
                        at(hcache, ring, (pbase + p_old + i) % R, 4 * w4), (plo, phi)
                    )
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        # S = scale * Q K^T, masked by union position u: old past kb + kk, recompute row i at P_old + i;
        # row t sees u in [t - c_t + c_0, c_0 - 1 + t].
        ninf = Float32(float("-inf"))
        row_lo = [group + 8 * h - cnt[group + 8 * h] + c0 for h in range(2)]
        for tile8 in range(warp, (nloc + 7) // 8, 8):
            acc = zeros((2, 4), Float32)
            krow = tile8 * 8 + group
            for ks in cutlass.range_constexpr(QK // 16):
                a = ldmatrix(
                    qmem.iterator + (lane % 16) * KROW + 16 * ks + 8 * (lane // 16)
                )
                b = (kw[krow, 8 * ks + quarter], kw[krow, 8 * ks + 4 + quarter])
                mma_into(acc[ks % 2, None], a, b, bf16=True)
            for h in cutlass.range_constexpr(2):
                t = group + 8 * h
                if t < q:
                    for e in cutlass.range_constexpr(2):
                        kk = tile8 * 8 + 2 * quarter + e
                        u = kb + kk
                        if kk >= own:
                            u = p_old + part + 8 * (kk - own)
                        ok = Int32((kk < nloc) & (u >= row_lo[h]) & (u <= c0 - 1 + t))
                        score = ninf
                        if ok != 0:
                            score = (acc[0, 2 * h + e] + acc[1, 2 * h + e]) * scale
                        S[t, kk] = score
        cute.arch.sync_threads()
        for t in range(warp, q, 8):
            m = ninf
            for kk in range(lane, nloc, 32):
                m = cute.arch.fmax(m, S[t, kk])
            for shift in cutlass.range_constexpr(5):
                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, 1 << shift))
            total = Float32(0)
            for kk in range(lane, n16, 32):
                p = Float32(0)
                if (kk < nloc) & (m != ninf):
                    p = cute.math.exp2((S[t, kk] - m) * Float32(LOG2E), fastmath=True)
                P[t, kk] = BFloat16(p)
                total += p
            total = warp_sum(total)
            if lane == 0:
                ml[t, 0], ml[t, 1] = m, total
        cute.arch.sync_threads()
        o = zeros((2, 4), Float32)
        mat = lane // 8
        for ks in range(n16 // 16):
            a = ldmatrix(
                P.iterator + (lane % 16) * self.p_cols + 16 * ks + 8 * (lane // 16)
            )
            vrow = 16 * ks + 8 * (mat % 2) + lane % 8
            bv = ldmatrix(
                vmem.iterator + vrow * VROW + 16 * warp + 8 * (mat // 2), trans=True
            )
            mma_into(o[0, None], a, (bv[0], bv[1]), bf16=True)
            mma_into(o[1, None], a, (bv[2], bv[3]), bf16=True)
        cute.arch.griddepcontrol_launch_dependents()
        for h in cutlass.range_constexpr(2):
            t = group + 8 * h
            if t < q:
                for nt in cutlass.range_constexpr(2):
                    push_float(
                        at(stage, part, t, 8 * nt + 2 * quarter),
                        (o[nt, 2 * h], o[nt, 2 * h + 1]),
                        bars,
                        warp,
                    )
        if lane < q:
            push_float(
                at(stage_ml, part, lane, 0), (ml[lane, 0], ml[lane, 1]), bars, warp
            )
        wait(bars)
        for e in range(tid, q * 8, 256):
            t, cp = e // 8, e % 8
            top = stage_ml[0, t, 0]
            for src in cutlass.range_constexpr(1, 8):
                top = cute.arch.fmax(top, stage_ml[src, t, 0])
            norm, lo, hi = Float32(0), Float32(0), Float32(0)
            for src in cutlass.range_constexpr(8):
                g = cute.math.exp2(
                    (stage_ml[src, t, 0] - top) * Float32(LOG2E), fastmath=True
                )
                norm = fma(g, stage_ml[src, t, 1], norm)
                lo = fma(g, stage[src, t, 2 * cp], lo)
                hi = fma(g, stage[src, t, 2 * cp + 1], hi)
            inv = Float32(1.0) / norm
            word = pack_pair(lo * inv, hi * inv, policy=None)
            store_words(at(value, r0 + t, head * VDIM + 16 * part + 2 * cp), (word,))


@cache
def compile_head_core_r(
    tokens, heads, q, top_k, rings, ring_rows, latent_slots, device_index
):
    """``DraftHeadCoreR`` (in-launch refresh) over a [rings, ring_rows, head_row] cache and the
    [latent_slots, 576] FP8 latent pool."""
    query = fake((tokens, heads, QK), (heads * QK, QK, 1))
    hr = head_row(heads)
    hcache = fake((rings, ring_rows, hr), (ring_rows * hr, hr, 1))
    indices = fake((tokens, top_k), (top_k, 1), torch.int32, 4)
    counts = fake((tokens,), (1,), torch.int32, 4)
    value = fake((tokens, heads * VDIM), (heads * VDIM, 1))
    kv = fake((latent_slots, ROW), (ROW, 1), torch.uint8)
    kv_b = fake((heads, NOPE + VDIM, LATENT), ((NOPE + VDIM) * LATENT, LATENT, 1))
    positions = fake((tokens,), (1,), torch.int64, 8)
    ring_ids = fake((tokens // q,), (1,), torch.int32, 4)
    args = (
        query,
        hcache,
        indices,
        counts,
        value,
        cutlass.Float32(1.0),
        positions,
        ring_ids,
    )
    args += (kv, kv_b, cutlass.Float32(1.0))
    with torch.accelerator.device_index(device_index):
        code = cute.compile(DraftHeadCoreR(heads, q, top_k), *args, make_fake_stream())
        return prepare_shared_carveout(code, device_index, 100)
