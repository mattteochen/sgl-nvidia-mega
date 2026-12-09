# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Stock FP32-cw auxiliary mixture, separate from the BF16-cw main read.

One cluster of seven CTAs per row; CTA c owns columns [1024 c, 1024 c + 1024). Each CTA forms
the stock score pass's chunk-c partial sums for every source, the seven CTAs exchange them over
DSMEM and add them in chunk order (the stock pass's serial order, so the scores are bitwise),
then each CTA mixes its own columns from the rows it already holds. The updated prefix row is
read from the aux row, which the consumer stored there, and the mixture replaces it in place
(each thread rewrites only the columns it read). No buffer besides the aux row.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint64

from ..common.primitives import (
    add_rn,
    alloc,
    asm,
    at,
    bf16,
    bf16x2,
    fma,
    launch,
    load_words,
    push_float,
    store_words,
    wait,
    warp_sum,
)


@asm(Float32, pure=True)
def aux_mul(a: Float32, b: Float32):
    # Keep stock score's materialized FP32 products separate from its sum.
    return "mul.rn.f32 $0,$1,$2;", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def aux_div(numerator: Float32, denominator: Float32):
    """Triton's div.full, including its non-RN approximate normal path."""
    return "div.full.f32 $0,$1,$2;", "=f,f,f", (numerator, denominator)


@asm(Float32, pure=True)
def aux_sqrt(value: Float32):
    return "sqrt.approx.ftz.f32 $0,$1;", "=f,f", (value,)


@asm(Float32, pure=True)
def aux_rrms(sumsq: Float32, eps: Float32):
    # Keep the same unqualified add as stock's PTX. ptxas may fuse the
    # constant divisor's multiply with epsilon; an explicit add.rn forbids it.
    code = "{ .reg .f32 mean,root; div.full.f32 mean,$1,0f45e00000; "
    code += "add.f32 mean,mean,$2; sqrt.approx.ftz.f32 root,mean; "
    return code + "div.full.f32 $0,0f3f800000,root; }", "=f,f,f", (sumsq, eps)


@asm(Float32, pure=True)
def aux_exp(value: Float32):
    code = "{ .reg .f32 x; mul.f32 x,$1,0f3fb8aa3b; ex2.approx.f32 $0,x; }"
    return code, "=f,f", (value,)


class AuxMixture:
    def __init__(self, nb):
        assert 2 * (nb + 1) <= 32  # one partial pair per source in a 32-float peer row
        self.nb = nb

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, (7, args[1].shape[0], 1), 256, 7)

    @cute.kernel
    def kernel(self, args):
        _, prefix, blocks, norm, query, _, _, eps, _ = args[:9]
        output = args[9]  # holds the updated prefix row on entry
        n: cutlass.Constexpr = self.nb + 1  # sources: saved blocks, then the prefix
        chunk, token, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = cutlass.utils.SmemAllocator()
        reductions = alloc(smem, Float32, (n, 2, 8))
        partials = alloc(smem, Float32, (7, 32))  # [chunk, 2 source + (sumsq, dot)]
        bar = alloc(smem, Uint64, 1, 8)
        if tid == 0:
            cute.arch.mbarrier_init(bar.iterator, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(bar.iterator, 7 * 2 * n * 4)
            cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.griddepcontrol_wait()
        col = chunk * 1024 + tid * 4
        combined = []
        for j in cutlass.range_constexpr(4):
            combined.append(aux_mul(Float32(norm[col + j]), Float32(query[col + j])))
        rows = []
        for source in cutlass.range_constexpr(n):
            ptr = at(output, token, col)
            if cutlass.const_expr(source < self.nb):
                ptr = (
                    blocks.iterator
                    + token * blocks.stride[0]
                    + source * blocks.stride[1]
                    + col
                )
            words = load_words(ptr, count=2, mutable=True)
            values = [
                bf16(words[0]),
                bf16(words[0], True),
                bf16(words[1]),
                bf16(words[1], True),
            ]
            rows.append(values)
            # The stock score pass: four adjacent BF16s per lane, pairwise FP32 FMAs, then the add.
            local_sq = add_rn(
                fma(values[0], values[0], aux_mul(values[2], values[2])),
                fma(values[1], values[1], aux_mul(values[3], values[3])),
            )
            local_dot = add_rn(
                fma(values[0], combined[0], aux_mul(values[2], combined[2])),
                fma(values[1], combined[1], aux_mul(values[3], combined[3])),
            )
            sq, dv = warp_sum(local_sq), warp_sum(local_dot)
            if lane == 0:
                reductions[source, 0, warp], reductions[source, 1, warp] = sq, dv
        cute.arch.sync_threads()
        cute.arch.cluster_wait()  # every peer armed its barrier
        if warp == 0:
            for source in cutlass.range_constexpr(n):
                s = warp_sum(reductions[source, 0, lane % 8], 8)
                d = warp_sum(reductions[source, 1, lane % 8], 8)
                if lane < 7:
                    slot = partials.iterator + chunk * 32 + 2 * source
                    push_float(slot, s, bar.iterator, Int32(lane))
                    push_float(slot + 1, d, bar.iterator, Int32(lane))
        wait(bar.iterator)
        # Lane j <= nb: source j's score, chunks added in order as the stock pass does.
        raw = Float32(float("-inf"))
        if lane <= self.nb:
            sumsq, dotv = Float32(0), Float32(0)
            for c in cutlass.range_constexpr(7):
                sumsq = add_rn(sumsq, partials[c, 2 * lane])
                dotv = add_rn(dotv, partials[c, 2 * lane + 1])
            raw = aux_mul(dotv, aux_rrms(sumsq, eps))
        maximum = raw
        for mask in cutlass.range_constexpr(5):
            maximum = cute.arch.fmax(
                maximum, cute.arch.shuffle_sync_bfly(maximum, 16 >> mask)
            )
        e = Float32(0)
        if lane <= self.nb:
            e = aux_exp(raw - maximum)
        total = warp_sum(e)
        p = aux_div(e, total)
        weights = [cute.arch.shuffle_sync(p, j) for j in range(n)]
        acc = [Float32(0) for _ in range(4)]
        for row in cutlass.range_constexpr(n):
            for j in cutlass.range_constexpr(4):
                acc[j] = fma(weights[row], rows[row][j], acc[j])
        store_words(
            at(output, token, col), (bf16x2(acc[0], acc[1]), bf16x2(acc[2], acc[3]))
        )
        cute.arch.griddepcontrol_launch_dependents()
