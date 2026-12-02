# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Top-8 routing for GLM-5.3-Flash (E=288, sigmoid scores + correction bias, 1 group).

1 warp (32 lanes) per token row; lane l holds 9 striped experts {32*j + l : j=0..8}
for 100% coalesced 128-byte warp loads. Supports FP32 or BF16 logits and FP32 or BF16
correction bias, matching FlashInfer TRT-LLM DeepSeekV3 routing semantics.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from . import ptx_helpers as P
from .constants import MAX_ROWS, NUM_EXPERTS, TOP_K

PER_LANE = NUM_EXPERTS // 32  # 9 experts per lane (9 * 32 = 288)
ALL_TAKEN_MASK = (1 << PER_LANE) - 1  # 0x1FF


@cute.jit
def top8_rows_288(scores, keys, lane: Int32):
    """Select one row's top-8 across 288 experts (9 striped experts per lane)."""
    taken = Uint32(0)
    chosen = Int32(0)
    for rnd in cutlass.range(TOP_K, unroll=1):
        best = Uint32(0)
        best_j = Int32(0)
        for j in cutlass.range_constexpr(PER_LANE - 1, -1, -1):
            if (((taken >> Uint32(j)) & Uint32(1)) == Uint32(0)) & (keys[j] >= best):
                best = keys[j]
                best_j = Int32(j)
        has = (taken & Uint32(ALL_TAKEN_MASK)) != Uint32(ALL_TAKEN_MASK)
        offer = Uint32(0)
        if has:
            offer = best
        top = cute.arch.warp_redux_sync(offer, "max")
        candidate = Uint32(0xFFFFFFFF)
        if has & (best == top):
            candidate = Uint32(32 * best_j + lane)
        winner = Int32(cute.arch.warp_redux_sync(candidate, "min"))
        if lane == (winner & 31):
            taken = taken | (Uint32(1) << Uint32(winner >> 5))
        if lane == rnd:
            chosen = winner
    source = chosen & 31
    mine = Float32(0.0)
    for j in cutlass.range_constexpr(PER_LANE):
        value = cute.arch.shuffle_sync(scores[j], source)
        if (chosen >> 5) == j:
            mine = value
    if lane >= TOP_K:
        mine = Float32(0.0)
    total = mine
    for offset in (16, 8, 4, 2, 1):
        total = P.routing_add(total, cute.arch.shuffle_sync_bfly(total, offset))
    return chosen, mine, total


class MoeRouteTop8_Flash:
    """Top-8 DeepSeekV3 router for E=288 (multi-CTA 1 warp/row, PDL-enabled)."""

    def __init__(
        self,
        max_rows: int = MAX_ROWS,
        multi_cta: bool = True,
        logits_bf16: bool = False,
        bias_bf16: bool = False,
    ):
        self.max_rows = int(max_rows)
        self.multi_cta = bool(multi_cta)
        self.logits_bf16 = bool(logits_bf16)
        self.bias_bf16 = bool(bias_bf16)

    @cute.jit
    def __call__(
        self,
        logits: Int64,
        bias: Int64,
        scale: Float32,
        ids_out: Int64,
        weights_out: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.multi_cta):
            self.kernel(logits, bias, scale, ids_out, weights_out, rows).launch(
                grid=[rows, 1, 1],
                block=[32, 1, 1],
                max_number_threads=[32, 1, 1],
                stream=stream,
                use_pdl=True,
            )
        else:
            self.kernel(logits, bias, scale, ids_out, weights_out, rows).launch(
                grid=[1, 1, 1],
                block=[32 * rows, 1, 1],
                max_number_threads=[32 * self.max_rows, 1, 1],
                stream=stream,
                use_pdl=True,
            )

    @cute.kernel
    def kernel(
        self,
        logits: Int64,
        bias: Int64,
        scale: Float32,
        ids_out: Int64,
        weights_out: Int64,
        rows: Int32,
    ):
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self.multi_cta):
            bid, _, _ = cute.arch.block_idx()
            n = bid
            lane = tid
        else:
            n = tid >> 5
            lane = tid & 31
        if n < rows:
            scores = []
            keys = []
            for j in cutlass.range_constexpr(PER_LANE):
                idx = 32 * j + lane
                if cutlass.const_expr(self.logits_bf16):
                    lv = P.bf16_to_f32(
                        P.ld_cg_u16(logits + Int64(n * NUM_EXPERTS + idx) * 2)
                    )
                else:
                    lv = P.ld_cg_f32(logits + Int64(n * NUM_EXPERTS + idx) * 4)
                if cutlass.const_expr(self.bias_bf16):
                    bv = P.bf16_to_f32(P.ld_nc_u16(bias + Int64(idx) * 2))
                else:
                    bv = P.ld_nc_f32(bias + Int64(idx) * 4)
                s = P.routing_sigmoid(lv)
                scores.append(s)
                keys.append(P.routing_key(s, bv))
            chosen, mine, total = top8_rows_288(scores, keys, lane)
            if lane < TOP_K:
                slot = Int64(n * TOP_K + lane) * 4
                P.st_global_b32(ids_out + slot, Uint32(chosen))
                P.st_global_b32f(
                    weights_out + slot, P.routing_weight(scale, mine, total)
                )
