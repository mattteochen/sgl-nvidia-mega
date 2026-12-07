# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Draft MLA query / value: the K3 megakernel's ``MlaQuery`` (tiled, B >= TILED_FROM) and
``MlaValue`` with the two DFlash2 draft differences, as subclasses so the target kernels
stay untouched:

- ``DraftMlaQuery``: DeepSeek interleaved RoPE on q_pe (FP32 rotation of the BF16 Q_B row,
  then FP8, as RopeQuantize) and on k_pe (rotated in BF16, then FP8, as the stock
  rotary_emb + set_mla_kv_buffer), at ``positions`` from the ``cos_sin`` cache
  ([max_pos, 64] FP32, cos | sin halves). Extra arguments after MlaQuery's: positions
  [tokens] int64, cos_sin. A CTA owns R = 24 Q_B rows of a head; interleaved pairs never
  straddle CTAs (neox halves would), so the rotation stays CTA-local.
- ``DraftMlaValue``: W_UV without the sigmoid output gate (the draft has none); arguments
  latent, w_uv, lengths, output.

``insert`` / ``tiled`` / ``kernel`` are the target's MlaQuery / MlaValue with only
those edits."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Uint32

from ..k3.common.primitives import (
    alloc,
    asm,
    at,
    bf16x2,
    bits_float,
    copy_evict,
    copy_g2s,
    copy_s2cluster,
    fma,
    fma2,
    fp8_bits,
    ldmatrix,
    load_bf16x8,
    load_words,
    mma_into,
    mul2,
    pack_pair,
    prefetch_l2,
    push_float,
    query_norm_rsqrt,
    smem_words,
    store_fp8_pair,
    store_shared_words,
    store_words,
    unpack_bf16,
    view,
    wait,
    warp_sum,
    zeros,
)
from ..k3.mla.query import KP, TILED_FROM, MlaQuery
from ..k3.mla.value import MlaValue

ROPE = 64


@asm(Uint32, pure=True)
def f16x2_fp8_pick(a, b, i: int):
    """FP16x2 of byte ``i`` of ``a`` (low half) and byte ``i`` of ``b`` (FP8 E4M3)."""
    sel = i | ((4 + i) << 4)
    code = f"{{ .reg .b32 w; .reg .b16 h; prmt.b32 w,$1,$2,{sel}; "
    code += "cvt.u16.u32 h,w; cvt.rn.f16x2.e4m3x2 $0,h; }"
    return code, "=r,r,r", (Uint32(a), Uint32(b))


class DraftMlaQuery(MlaQuery):
    absorbed = True  # False: DraftMlaQueryHead (BF16 head-space query, no W_UK)

    def __init__(self, heads: int, batch: int, *, interleave: bool = True):
        super().__init__(heads, batch)
        if not self.wide:
            raise ValueError(
                f"DraftMlaQuery runs the tiled kernel: batch {batch} < {TILED_FROM[heads]}"
            )
        if not interleave:
            raise NotImplementedError("neox RoPE halves straddle the cluster's CTAs")

    @cute.jit
    def rotate(self, args, qpe, tok0, part, head, qsi, tid):
        """RoPE of this CTA's q_pe rows (Q_B rows R*part .. R*part + R that are >= 128),
        FP32, then FP8 into the query row."""
        output, positions, cos_sin = args[10], args[11], args[12]
        R, T = self.rows, self.tokens
        for e in range(tid, T * (R // 2), 256):
            t, k = e // (R // 2), e % (R // 2)
            p = R * part + 2 * k
            if (p >= 128) & self.live(tok0 + t):
                d = p - 128
                pos = Int32(positions[tok0 + t])
                cos, sin = cos_sin[pos, d // 2], cos_sin[pos, ROPE // 2 + d // 2]
                x1, x2 = qpe[t, d], qpe[t, d + 1]
                output[tok0 + t, head, 512 + d] = fp8_bits((x1 * cos - x2 * sin) * qsi)
                output[tok0 + t, head, 513 + d] = fp8_bits((x2 * cos + x1 * sin) * qsi)

    @cute.jit
    def insert(self, args, ss, tok0, j, valid, tid):
        """RMSNorm the current latent KV row of request tok0 + j and write it, with
        k_pe rotated at the row's position, to its FP8 cache slot."""
        cache, slots = args[5:7]
        slot = cutlass.Int64(-1)
        if valid:
            slot = slots[tok0 + j]
        if slot >= 0:
            page, offset = slot // cache.shape[1], slot % cache.shape[1]

            def sink(i, byte):
                cache[page, offset, i] = byte

            self.kv_row(args, ss, tok0 + j, tid, sink)

    @cute.jit
    def kv_row(self, args, ss, row, tid, sink):
        """The FP8 cache bytes of token ``row``'s KV (kv_a RMSNorm -> BF16 -> FP8;
        k_pe rotated in BF16 -> FP8, as the stock rotary_emb + set_mla_kv_buffer),
        handed to ``sink(byte index, byte)``. Two CTA barriers: every thread calls it."""
        qkv, w_kva, (k_scale_inv, eps) = args[0], args[2], args[8:10]
        lane, warp = tid % 32, tid // 32
        ksi = k_scale_inv[0]
        xx = cute.make_rmem_tensor(8, Float32)
        total = Float32(0)
        if tid < 64:
            values = load_bf16x8(at(qkv, row, 1536 + tid * 8), mutable=True)
            for i in cutlass.range_constexpr(8):
                xx[i] = values[i]
                total = fma(values[i], values[i], total)
        total = warp_sum(total)
        cute.arch.sync_threads()
        if (lane == 0) & (warp < 2):
            ss[warp, 0] = total
        cute.arch.sync_threads()
        if tid < 64:
            mean = fma(ss[0, 0] + ss[1, 0], Float32(1 / 512), eps)
            rr = cute.math.rsqrt(mean, fastmath=True)
            weights = load_bf16x8(w_kva.iterator + tid * 8)
            for i in cutlass.range_constexpr(8):
                normed = Float32(BFloat16(xx[i] * rr * weights[i]))
                sink(tid * 8 + i, fp8_bits(normed * ksi))
        elif tid < 72:
            c = tid - 64
            values = load_bf16x8(at(qkv, row, 2048 + c * 8), mutable=True)
            positions, cos_sin = args[11], args[12]
            pos = Int32(positions[row])
            for m in cutlass.range_constexpr(4):
                i = c * 4 + m  # interleaved pair (2i, 2i + 1)
                cos, sin = cos_sin[pos, i], cos_sin[pos, ROPE // 2 + i]
                x1, x2 = values[2 * m], values[2 * m + 1]
                # The stock path rotates k_pe in BF16 (rotary_emb), then quantizes.
                r1 = Float32(BFloat16(x1 * cos - x2 * sin))
                r2 = Float32(BFloat16(x2 * cos + x1 * sin))
                sink(512 + c * 8 + 2 * m, fp8_bits(r1 * ksi))
                sink(513 + c * 8 + 2 * m, fp8_bits(r2 * ksi))

    @cute.kernel
    def tiled(self, args):
        """MlaQuery.tiled with q_pe rotated (``rotate``) before its FP8 store."""
        tid, _, _ = cute.arch.thread_idx()
        part, head, tok0 = cute.arch.block_idx()
        tok0 *= self.tokens
        self.query_tile(args, cutlass.utils.SmemAllocator())
        if cutlass.const_expr(self.dcp):
            self.publish(args, tok0, tid)
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.dcp):
            self.gathered(args, tid)
        self.finish(args, tid, part, head, tok0)

    @cute.jit
    def query_tile(
        self,
        args,
        smem,
        early_release: cutlass.Constexpr[bool] = True,
        trigger: cutlass.Constexpr[bool] = True,
    ):
        """The query of this CTA's tile, as FP8 bytes in ``output``; returns the x
        tile and the W_UK tile (both dead after this) and the norm scratch for reuse.
        ``early_release``: arrive (relaxed) on the cluster barrier once this CTA's qn
        rows are delivered, so peers may exit; the caller then waits. Without it the
        caller arrives itself, after the query stores. ``trigger``: release the PDL
        dependents right after the wait; without it the caller triggers them.

        B>8: T requests per CTA. Q_B fragments load to registers before the PDL
        wait; in-place RMSNorm of the staged rows, split-K Q_B MMAs over the warps,
        nope rows gathered from the six producing CTAs by bulk DSMEM copies (into the
        dead x rows), then W_UK MMAs (warp w owns latent columns 8w..8w+7)."""
        qkv, w_qa, w_qb, w_uk, q_scale_inv = (args[i] for i in (0, 1, 3, 4, 7))
        eps, output = args[9], args[10]
        tid, _, _ = cute.arch.thread_idx()
        part, head, tok0 = cute.arch.block_idx()
        tok0 *= self.tokens
        T, R, L = self.tokens, self.rows, self.latent
        MT, senders = T // 16, (128 + R - 1) // R
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        xq = alloc(smem, BFloat16, (T, KP), 128)
        uk = alloc(smem, BFloat16, (128, L + 8), 128)  # 144 B rows for ldmatrix
        qa = alloc(smem, BFloat16, 1536)
        ss = alloc(smem, Float32, (8, 2))
        qpe = alloc(smem, Float32, (T, ROPE))  # this CTA's q_pe rows, before RoPE
        barq = smem.allocate(cutlass.Uint64, 8)
        # After the Q_B MMAs the x rows hold the split-K partials, then our nope rows
        # and the six producers' (peers write them only after our cluster arrival).
        red = view(xq.iterator, 0, Float32, (8, T * R // 32, 32), (T * R, 32, 1))
        qblk = view(xq.iterator, 8 * T * R * 4, BFloat16, (T, R), (R, 1))
        qn = view(xq.iterator, 9 * T * R * 4, BFloat16, (senders, T, R), (T * R, R, 1))
        if tid == 0:
            cute.arch.mbarrier_init(barq, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(barq, senders * T * R * 2)
        # Split-K Q_B: warp w owns k = 192w..192w+191 (8 values per lane and 32-wide
        # chunk; the x fragments use the same permutation). L2 now, registers later.
        rows = head * 192 + part * R + group
        qb_at = [
            [
                at(w_qb, rows + 8 * n, (6 * warp + cc) * 32 + 8 * quarter)
                for n in range(3)
            ]
            for cc in range(6)
        ]
        for chunk in qb_at:
            for address in chunk:
                prefetch_l2(address)
        if cutlass.const_expr(self.absorbed):
            for c in range(tid, 128 * L // 8, 256):
                p, j = c // (L // 8), c % (L // 8)
                dst = uk.iterator + p * (L + 8) + j * 8
                copy_evict(dst, at(w_uk, head, p, part * L + j * 8))
        if tid < 192:
            copy_evict(qa.iterator + tid * 8, w_qa.iterator + tid * 8)
        cute.arch.cp_async_commit_group()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(trigger):
            cute.arch.griddepcontrol_launch_dependents()
        for c in range(tid, T * 192, 256):
            t, j = c // 192, c % 192
            if self.live(tok0 + t):
                copy_g2s(xq.iterator + t * KP + j * 8, at(qkv, tok0 + t, j * 8))
        cute.arch.cp_async_commit_group()
        qsi = q_scale_inv[0]
        # The KV insert overlaps the staging of x (CTA j of the tile owns request j).
        j = head * self.cluster + part
        self.insert(args, ss, tok0, j, (j < T) & self.live(tok0 + j), tid)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        # Packed FP32 pairs: the same IEEE ops in the same order as the scalar form.
        gamma = []
        for i in cutlass.range_constexpr(6):
            gamma += list(load_bf16x8(qa.iterator + 256 * i + 8 * lane, shared=True))
        for pair in cutlass.range_constexpr(T // 16):  # requests warp + 8k, two at once
            xrows = [xq.iterator + (warp + 16 * pair + 8 * h) * KP for h in range(2)]
            values: list = []
            rr: list = []
            for h in cutlass.range_constexpr(2):
                values.append([])
                for i in cutlass.range_constexpr(6):
                    for word in smem_words(xrows[h] + 256 * i + 8 * lane):
                        values[h] += list(unpack_bf16(word))
            for h in cutlass.range_constexpr(2):
                zero = Float32(0), Float32(0)
                chains = [zero, zero]  # (0, 1), (2, 3): element e feeds chain e % 4
                for e in cutlass.range_constexpr(0, 48, 2):
                    x = values[h][e], values[h][e + 1]
                    chains[e % 4 // 2] = fma2(x, x, chains[e % 4 // 2])
                (c0, c1), (c2, c3) = chains
                rr.append(query_norm_rsqrt(warp_sum((c0 + c1) + (c2 + c3)), eps))
            for h in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(6):
                    words = []
                    for e in cutlass.range_constexpr(8 * i, 8 * i + 8, 2):
                        x = values[h][e], values[h][e + 1]
                        y = mul2(mul2(x, (rr[h], rr[h])), (gamma[e], gamma[e + 1]))
                        words.append(bf16x2(*y))
                    store_shared_words(xrows[h] + 256 * i + 8 * lane, tuple(words))
        qbr = [[load_words(address, count=4) for address in chunk] for chunk in qb_at]
        cute.arch.sync_threads()
        acc = zeros((MT * 3, 4), Float32)
        for cc in cutlass.range_constexpr(6):
            k = (6 * warp + cc) * 32 + 8 * quarter
            z = qbr[cc]
            for m in cutlass.range_constexpr(MT):
                x, y = (
                    load_words(xq.iterator + r * KP + k, count=4, shared=True)
                    for r in (16 * m + group, 16 * m + group + 8)
                )
                for n in cutlass.range_constexpr(3):
                    for s in cutlass.range_constexpr(2):
                        a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                        b = (z[n][2 * s], z[n][2 * s + 1])
                        mma_into(acc[m * 3 + n, None], a, b, bf16=True)
        cute.arch.sync_threads()
        # x is consumed: peers may fill qn. They fill it with async-proxy DSMEM bulk copies over rows
        # this CTA read through the generic proxy, so the reads are fenced against the async proxy
        # and the arrival releases them (a relaxed arrival does not order this write-after-read).
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.cluster_arrive()
        for i in cutlass.range_constexpr(MT * 12):
            red[warp, i, lane] = acc[i // 4, i % 4]
        cute.arch.sync_threads()
        for e in range(tid, T * R, 256):
            i, ln = e // 32, e % 32
            value = Float32(0)
            for w in cutlass.range_constexpr(8):
                value += red[w, i, ln]
            value = Float32(BFloat16(value))
            tile, c = i // 4, i % 4
            t = 16 * (tile // 3) + ln // 4 + 8 * (c // 2)
            r = 8 * (tile % 3) + 2 * (ln % 4) + c % 2
            p = R * part + r
            if p < 128:
                if cutlass.const_expr(self.absorbed):
                    qblk[t, r] = BFloat16(value)
                elif self.live(tok0 + t):
                    output[tok0 + t, head, p] = BFloat16(value)
            elif self.live(tok0 + t):
                qpe[t, p - 128] = value
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        self.rotate(args, qpe, tok0, part, head, qsi, tid)
        cute.arch.cluster_wait()
        if cutlass.const_expr(not self.absorbed):  # no nope gather, no W_UK
            if cutlass.const_expr(early_release):
                cute.arch.cluster_arrive_relaxed()
        else:
            if (part < senders) & (tid < self.cluster):
                copy_s2cluster(
                    qn.iterator + part * T * R, qblk.iterator, barq, tid, size=T * R * 2
                )
            wait(barq)
            if cutlass.const_expr(early_release):
                cute.arch.cluster_arrive_relaxed()  # peers may exit once qblk is delivered
            b_frags = [
                ldmatrix(
                    uk.iterator + (32 * kp + lane) * (L + 8) + 8 * warp, trans=True
                )
                for kp in range(4)
            ]
            for m in cutlass.range_constexpr(MT):
                out = zeros(4, Float32)
                t = 16 * m + lane % 8 + 8 * ((lane // 8) % 2)
                for ks in cutlass.range_constexpr(8):
                    p = 16 * ks + 8 * (lane // 16)
                    a = ldmatrix(qn.iterator + ((p // R) * T + t) * R + p % R)
                    b = b_frags[ks // 2][2 * (ks % 2) : 2 * (ks % 2) + 2]
                    mma_into(out, a, b, bf16=True)
                for h in cutlass.range_constexpr(2):  # rows group, group + 8: 2 bytes
                    row = 16 * m + group + 8 * h
                    if self.live(tok0 + row):
                        lo, hi = (
                            Float32(BFloat16(out[2 * h + e])) * qsi for e in range(2)
                        )
                        col = L * part + 8 * warp + 2 * quarter
                        store_fp8_pair(at(output, tok0 + row, head, col), lo, hi)
        return xq, uk, ss


class DraftMlaQueryHead(DraftMlaQuery):
    """``DraftMlaQuery`` for the head-space window cache (hscore.py): the query stays in head
    space, ``output`` [tokens, heads, 192] BF16 = q_nope (Q_B rows 0..127, the BF16 rounding
    the absorbed path feeds W_UK) | q_pe rotated in FP32 at the row's position, then BF16;
    no W_UK, no FP8, no q_scale. The KV insert (FP8 latent row) is unchanged."""

    absorbed = False

    @cute.jit
    def rotate(self, args, qpe, tok0, part, head, qsi, tid):
        output, positions, cos_sin = args[10], args[11], args[12]
        R, T = self.rows, self.tokens
        for e in range(tid, T * (R // 2), 256):
            t, k = e // (R // 2), e % (R // 2)
            p = R * part + 2 * k
            if (p >= 128) & self.live(tok0 + t):
                d = p - 128
                pos = Int32(positions[tok0 + t])
                cos, sin = cos_sin[pos, d // 2], cos_sin[pos, ROPE // 2 + d // 2]
                x1, x2 = qpe[t, d], qpe[t, d + 1]
                output[tok0 + t, head, 128 + d] = BFloat16(x1 * cos - x2 * sin)
                output[tok0 + t, head, 129 + d] = BFloat16(x2 * cos + x1 * sin)


class DraftMlaValue(MlaValue):
    @cute.kernel
    def kernel(self, args):
        latent, w_uv, lengths, output = args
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
                lo, hi = Float32(0), Float32(0)
                if lengths[t // self.q] > 0:
                    lo, hi = (Float32(BFloat16(acc[2 * r + e])) for e in range(2))
                store_words(at(output, t, col), (bf16x2(lo, hi),))


KEY_ROW = 592  # bytes per shared key row: 576 + 16 (word stride 148: 4-byte reads conflict-free)
LOG2E = 1.4426950408889634


class DraftMlaAttention(DraftMlaQuery):
    """The draft layer's whole MLA core in one launch: ``DraftMlaQuery``'s tiled
    query (its FP8 bytes still land in ``output``, the core's input today), then per request
    of ``q`` rows in the tile, inside the head's 8-CTA cluster:

    - keys: the request's sliding window as SGLang lists it (``indices`` [rows, top_k] flat
      FP8 cache rows, ``counts`` [rows]). The list is position-ascending and, at DCP 1,
      position-contiguous (mla_window_sparse_indices writes ``lo + offs`` ascending, also
      above a min_pos floor), so row t's window is the suffix of row 0's from index
      t - c_t + c_0 on, plus the block rows up to its own. The past keys (row 0's list
      without its last entry, the block's first row) are split in contiguous eighths over
      the CTAs; block row j's key is CTA j % 8's, recomputed with ``insert``'s arithmetic
      (``kv_row``: the same bytes) instead of read back, so no cluster waits on another
      cluster's cache write;
    - QK^T: FP8 x FP8 ``mma`` (m16n8k32, FP32 accumulation) of the FP8 query (the bytes
      the core reads today) and the FP8 keys, times ``bmm1`` (softmax scale x q_scale x
      k_scale, the core's); exact softmax over the CTA's keys (at most ``self.keys``);
    - PV: FP16 ``mma`` of P (FP16) and the latent (FP8 -> FP16 exact), FP32 accumulation;
    - merge: warp w's latent columns 64w.. go to CTA w by DSMEM with (max, sum); CTA c merges
      its 64 columns, scales by ``bmm2`` (the core's, FP8 V raw), rounds to BF16 once (the
      core's BF16 latent) and broadcasts them to every CTA;
    - W_UV: CTA c computes value columns 16c.. of its head (FP32 accumulation, one BF16
      rounding, as DraftMlaValue) into ``value`` [rows, heads * 128].

    Not bitwise with the chain it replaces (fmha + DraftMlaValue): other split and
    accumulation orders, P in FP16. Extra arguments after DraftMlaQuery's: indices,
    counts, w_uv [heads, 512, 128] (latent contiguous), value, bmm1, bmm2.

    Preconditions (raised at build): DCP 1 (the cyclic DCP layout breaks the contiguous
    window); q <= 16 rows per request (one M=16 MMA tile) dividing the row tile; the
    caller's KV ring keeps every key of a window apart from the block's slots (rows per
    request >= window + q), since the block rows are written in the same kernel."""

    def __init__(self, heads: int, batch: int, *, q: int, top_k: int):
        super().__init__(heads, batch)
        if q > 16 or self.tokens % q:
            raise ValueError(
                f"{q} rows per request: one 16-row MMA tile tiling {self.tokens}"
            )
        self.q = q
        past = (max(top_k - 1, 0) + 7) // 8
        self.keys = (past + (q + 7) // 8 + 15) // 16 * 16
        # Phase buffers in the dead x tile (bytes).
        T, K = self.tokens, self.keys
        self.s_cols, self.p_cols = K + 4, K + 8
        o = 0
        self.at_s, o = o, o + 16 * self.s_cols * 4
        self.at_p, o = o, o + 16 * self.p_cols * 2
        self.at_ml, o = o, o + 16 * 2 * 4
        self.at_stage, o = o, o + 8 * q * 64 * 4
        self.at_stage_ml, o = o, o + 8 * q * 2 * 4
        self.at_cnt, o = o, o + 16 * 4
        self.at_latent, o = o, o + 16 * 520 * 2  # 1040 B rows for ldmatrix
        if o > T * KP * 2:
            raise ValueError(
                f"attention scratch {o} B exceeds the x tile {T * KP * 2} B"
            )
        # In the W_UK tile: the request's FP8 query rows, then the W_UV split-K partials.
        self.at_red = 16 * KEY_ROW
        if self.at_red + 8 * 16 * 16 * 4 > 128 * (self.latent + 8) * 2:
            raise ValueError("query rows + W_UV partials exceed the W_UK tile")

    @cute.jit
    def past_keys(self, counts, r0, part):
        """(c_0, first index, count) of this CTA's contiguous eighth of the request's past
        keys (row 0's window list without its last entry, the block's first row)."""
        c0 = Int32(counts[r0])
        per = (c0 - 1 + 7) // 8
        kb = part * per
        own = c0 - 1 - kb
        if own > per:
            own = per
        if own < 0:
            own = Int32(0)
        return c0, kb, own

    @cute.jit
    def gather(self, args, keys, r0, part, tid):
        """16 B cp.async copies of this CTA's past keys (576 B rows) into ``keys``, as
        their own commit group. (cp.async.bulk rows on an mbarrier faulted with 719 here,
        issued before or after the PDL wait, with or without the expect armed first;
        s2h / s2i, not diagnosed.)"""
        cache, indices, counts = args[5], args[13], args[14]
        _, kb, own = self.past_keys(counts, r0, part)
        for e in range(tid, own * 36, 256):
            k, c = e // 36, e % 36
            flat = cutlass.Int64(indices[r0, kb + k])
            copy_g2s(
                keys.iterator + k * KEY_ROW + 16 * c,
                cache.iterator + flat * 576 + 16 * c,
            )
        cute.arch.cp_async_commit_group()

    @cute.kernel
    def tiled(self, args):
        indices, counts, w_uv, value, bmm1, bmm2 = args[13:19]
        output = args[10]
        tid, _, _ = cute.arch.thread_idx()
        part, head, tile = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        T, q, K = self.tokens, self.q, self.keys
        tok0 = tile * T
        smem = cutlass.utils.SmemAllocator()
        keys = alloc(smem, cutlass.Uint8, (K, KEY_ROW), 128)
        requests = T // q
        bars = smem.allocate(cutlass.Uint64, 2 * requests)
        if tid == 0:
            for r in cutlass.range_constexpr(requests):
                cute.arch.mbarrier_init(bars + 2 * r, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bars + 2 * r, 8 * q * (64 + 2) * 4
                )
                cute.arch.mbarrier_init(bars + 2 * r + 1, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bars + 2 * r + 1, 8 * q * 64 * 2
                )
            cute.arch.mbarrier_init_fence()
        # W_UV B fragments of value columns 16 * part + 8n + group, latent 64w + 16k + ...:
        # weights, read before the PDL wait inside the query.
        wuv = [
            [
                [
                    load_words(
                        at(
                            w_uv,
                            head,
                            64 * warp + 16 * k + 8 * h + 2 * quarter,
                            16 * part + 8 * n + group,
                        ),
                        count=1,
                    )[0]
                    for h in range(2)
                ]
                for n in range(2)
            ]
            for k in range(4)
        ]
        # The first request's past keys are complete at launch (earlier rounds wrote them;
        # the window list comes from a kernel that finished before this one's PDL
        # predecessor started): gather them now, under the query phase.
        # The query phase's first cp.async wait also drains these: they have had the
        # whole PDL wait and x staging to land.
        if self.live(tok0):
            self.gather(args, keys, tok0, part, tid)
        # The next DraftFused (14 clusters of 8 CTAs, each a whole SM's registers) is released only
        # after the last request's P V: released at the query, it would place beside this grid's 48
        # SMs and run slower; the merge, W_UV and stores that remain cover its weight preload.
        xq, uk, ss = self.query_tile(args, smem, early_release=False, trigger=False)
        # Every part's FP8 query bytes of this head are in ``output`` (release, acquire),
        # and every CTA has its qn rows, so no bulk copy still reads a peer's x tile.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        # view() offsets count elements of its base pointer: byte pointers for byte offsets.
        base = cute.recast_ptr(xq.iterator, dtype=cutlass.Uint8)
        wuk = cute.recast_ptr(uk.iterator, dtype=cutlass.Uint8)
        S = view(base, self.at_s, Float32, (16, self.s_cols), (self.s_cols, 1))
        P = view(base, self.at_p, cutlass.Float16, (16, self.p_cols), (self.p_cols, 1))
        ml = view(base, self.at_ml, Float32, (16, 2), (2, 1))
        stage = view(base, self.at_stage, Float32, (8, q, 64), (q * 64, 64, 1))
        stage_ml = view(base, self.at_stage_ml, Float32, (8, q, 2), (q * 2, 2, 1))
        cnt = view(base, self.at_cnt, Int32, (16,), (1,))
        latent = view(base, self.at_latent, BFloat16, (16, 520), (520, 1))
        qf = view(wuk, 0, cutlass.Uint8, (16, KEY_ROW), (KEY_ROW, 1))
        red = view(wuk, self.at_red, Float32, (8, 16, 16), (256, 16, 1))
        kw = view(keys.iterator, 0, Uint32, (K, KEY_ROW // 4), (KEY_ROW // 4, 1))
        qw = view(qf.iterator, 0, Uint32, (16, KEY_ROW // 4), (KEY_ROW // 4, 1))
        lw = view(latent.iterator, 0, Uint32, (16, 260), (260, 1))
        # Padding rows of the M=16 tiles stay zero: query, P, latent.
        for e in range(tid, (16 - q) * (KEY_ROW // 4), 256):
            qw[q + e // (KEY_ROW // 4), e % (KEY_ROW // 4)] = Uint32(0)
        for e in range(tid, (16 - q) * 260, 256):
            lw[q + e // 260, e % 260] = Uint32(0)
        for e in range(tid, 16 * self.p_cols, 256):
            P[e // self.p_cols, e % self.p_cols] = cutlass.Float16(0)
        cute.arch.sync_threads()
        ninf = Float32(float("-inf"))
        for r in range(requests):
            r0 = tok0 + r * q
            if self.live(r0):
                if r > 0:  # peers refill stage / latent only after this CTA read them
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                if r > 0:
                    self.gather(args, keys, r0, part, tid)
                c0, kb, own = self.past_keys(counts, r0, part)
                npast = c0 - 1
                nloc = own
                if part < q:
                    nloc = own + (q - 1 - part) // 8 + 1
                n16 = (nloc + 15) // 16 * 16
                if tid < q:
                    cnt[tid] = Int32(counts[r0 + tid])
                for e in range(tid, q * 36, 256):
                    t, c = e // 36, e % 36
                    copy_g2s(
                        qf.iterator + t * KEY_ROW + 16 * c,
                        at(output, r0 + t, head, 16 * c),
                    )
                cute.arch.cp_async_commit_group()
                for e in range(tid, (n16 - nloc) * (KEY_ROW // 4), 256):
                    kw[nloc + e // (KEY_ROW // 4), e % (KEY_ROW // 4)] = Uint32(0)
                for b in cutlass.range_constexpr((q + 7) // 8):
                    j = part + 8 * b
                    if j < q:
                        slot = own + b

                        def sink(i, byte):
                            keys[slot, i] = byte

                        self.kv_row(args, ss, r0 + j, tid, sink)
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                # S = Q K^T * bmm1, masked: warp w takes key octets w, w + 8, ... Two
                # accumulator chains (even / odd k32 steps) halve the dependent mma chain.
                # Row t sees union positions >= t - c_t + c_0 (rows group, group + 8).
                # (cnt rows >= q are stale; their lo is never used.)
                row_lo = [group + 8 * h - cnt[group + 8 * h] + c0 for h in range(2)]
                for tile8 in range(warp, (nloc + 7) // 8, 8):
                    acc = zeros((2, 4), Float32)
                    krow = tile8 * 8 + group
                    for ks in cutlass.range_constexpr(18):
                        w0 = 8 * ks + quarter
                        a = (
                            qw[group, w0],
                            qw[group + 8, w0],
                            qw[group, w0 + 4],
                            qw[group + 8, w0 + 4],
                        )
                        mma_into(
                            acc[ks % 2, None],
                            a,
                            (kw[krow, w0], kw[krow, w0 + 4]),
                            fp8=True,
                        )
                    for h in cutlass.range_constexpr(2):
                        t = group + 8 * h
                        if t < q:
                            for e in cutlass.range_constexpr(2):
                                kk = tile8 * 8 + 2 * quarter + e
                                # Union position u: past keys at kb + kk, block row j at
                                # c_0 - 1 + j; row t sees u in [lo_t, c_0 - 1 + t].
                                ok = Int32(0)
                                if kk < own:
                                    ok = Int32(kb + kk >= row_lo[h])
                                elif kk < nloc:
                                    j = part + 8 * (kk - own)
                                    ok = Int32((j <= t) & (npast + j >= row_lo[h]))
                                score = ninf
                                if ok != 0:
                                    score = (
                                        acc[0, 2 * h + e] + acc[1, 2 * h + e]
                                    ) * bmm1
                                S[t, kk] = score
                cute.arch.sync_threads()
                # Exact softmax over the CTA's keys: warp t owns row t.
                for t in range(warp, q, 8):
                    m = ninf
                    for kk in range(lane, nloc, 32):
                        m = cute.arch.fmax(m, S[t, kk])
                    for shift in cutlass.range_constexpr(5):
                        m = cute.arch.fmax(
                            m, cute.arch.shuffle_sync_bfly(m, 1 << shift)
                        )
                    total = Float32(0)
                    for kk in range(lane, n16, 32):
                        p = Float32(0)
                        if (kk < nloc) & (m != ninf):
                            p = cute.math.exp2(
                                (S[t, kk] - m) * Float32(LOG2E), fastmath=True
                            )
                        P[t, kk] = cutlass.Float16(p)
                        total += p
                    total = warp_sum(total)
                    if lane == 0:
                        ml[t, 0], ml[t, 1] = m, total
                cute.arch.sync_threads()
                # O = P V over latent columns 64w.. (FP8 -> FP16 exact). Tile nt's column
                # j is latent 64w + 8j + nt: lane group g owns 8 adjacent latent bytes per
                # key row, one LDS.64 per row for all 8 tiles (bank-conflict free at the
                # 592 B row stride).
                o = zeros((8, 4), Float32)
                for ks in range(n16 // 16):
                    a = ldmatrix(
                        P.iterator
                        + (lane % 16) * self.p_cols
                        + 16 * ks
                        + 8 * (lane // 16)
                    )
                    k0 = 16 * ks + 2 * quarter
                    rowp = keys.iterator + k0 * KEY_ROW + 64 * warp + 8 * group
                    v0, v1, v8, v9 = (
                        load_words(rowp + d * KEY_ROW, count=2, shared=True)
                        for d in (0, 1, 8, 9)
                    )
                    for nt in cutlass.range_constexpr(8):
                        wi, bi = nt // 4, nt % 4
                        b0 = f16x2_fp8_pick(v0[wi], v1[wi], bi)
                        b1 = f16x2_fp8_pick(v8[wi], v9[wi], bi)
                        mma_into(o[nt, None], a, (b0, b1))
                if r == requests - 1:
                    cute.arch.griddepcontrol_launch_dependents()
                # Warp w's columns -> CTA w, with this CTA's (max, sum) per row: thread
                # (group, quarter) holds columns 16 quarter + 8 e + nt of row group.
                bar_m, bar_l = bars + 2 * r, bars + 2 * r + 1
                if group < q:
                    for e in cutlass.range_constexpr(2):
                        for half in cutlass.range_constexpr(2):
                            vals = tuple(o[4 * half + i, e] for i in range(4))
                            push_float(
                                at(stage, part, group, 16 * quarter + 8 * e + 4 * half),
                                vals,
                                bar_m,
                                warp,
                            )
                if lane < q:
                    push_float(
                        at(stage_ml, part, lane, 0),
                        (ml[lane, 0], ml[lane, 1]),
                        bar_m,
                        warp,
                    )
                wait(bar_m)
                # Merge this CTA's 64 latent columns, round once to BF16, send to all.
                for e in range(tid, q * 32, 256):
                    t, cp = e // 32, e % 32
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
                    scale = bmm2 / norm
                    word = pack_pair(lo * scale, hi * scale, policy=None)
                    for peer in cutlass.range_constexpr(8):
                        push_float(
                            at(latent, t, 64 * part + 2 * cp),
                            bits_float(word),
                            bar_l,
                            peer,
                        )
                wait(bar_l)
                # value[:, 16 part + v] = latent @ W_UV slice: split-K over warps (latent 64w..).
                acc2 = zeros((2, 4), Float32)
                for k in cutlass.range_constexpr(4):
                    a = ldmatrix(
                        latent.iterator
                        + (lane % 16) * 520
                        + 64 * warp
                        + 16 * k
                        + 8 * (lane // 16)
                    )
                    for n in cutlass.range_constexpr(2):
                        mma_into(
                            acc2[n, None], a, (wuv[k][n][0], wuv[k][n][1]), bf16=True
                        )
                if group < q:
                    for n in cutlass.range_constexpr(2):
                        for e in cutlass.range_constexpr(2):
                            red[warp, group, 8 * n + 2 * quarter + e] = acc2[n, e]
                cute.arch.sync_threads()
                for e in range(tid, q * 8, 256):
                    t, v = e // 8, 2 * (e % 8)
                    s0, s1 = Float32(0), Float32(0)
                    for w in cutlass.range_constexpr(8):
                        s0 += red[w, t, v]
                        s1 += red[w, t, v + 1]
                    word = pack_pair(s0, s1, policy=None)
                    store_words(at(value, r0 + t, head * 128 + 16 * part + v), (word,))
                cute.arch.sync_threads()
