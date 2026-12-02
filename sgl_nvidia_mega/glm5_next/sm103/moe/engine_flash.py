# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Persistent SM103 NVFP4 MoE engine for GLM-5.3-Flash:
  E = 288, H = 4096, top_k = 8, inter in {256 (TP8), 512 (TP4), 1024 (TP2)},
  M <= 32, exact swiglu_limit = 10.0 clamping in FP32 registers.

Key SM103 architectural properties for H = 4096 (K_CTA = 1024, 4-CTA cluster):
- FC1 = 2 ring chunks (36,864 B each, 16 tcgen05 NVFP4 MMAs 128x8x64 per CTA)
- FC2 = 1 ring chunk (36,864 B = 8 tiles of 128 rows, 8 tcgen05 NVFP4 MMAs per CTA)
  -> EVERY ring chunk is uniformly BIG = 36,864 B (zero partial tail chunks!)
- Exact swiglu_limit = 10.0 in FP32 registers inside routed_h:
    gate = min(gate, 10.0)          (upper clamp only)
    up   = clamp(up, -10.0, +10.0)  (symmetric clamp)
    out  = silu(gate) * up
- 288 threads (9 warps) = exact 1-thread-per-expert in-SMEM tile packing (~0.5 us)
- Deferred FP32 accumulation (out_fp32 [M, 4096]) compatible with fused 1-shot
  AR + mHC in-place zeroing, plus standalone PDL Fp32ZeroToBf16 finalizer.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapL2Promotion,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)
from cutlass.memory import SmemAllocator

from . import ptx_helpers as P
from .constants import HIDDEN, NUM_EXPERTS, SWIGLU_LIMIT, TOP_K
from .routing import PER_LANE, top8_rows_288

# ------------------------------------------------------------------ H=4096 cluster geometry
CLUSTER = 4
K_CTA = HIDDEN // CLUSTER  # 1024
FC1_BYTES = HIDDEN // 2  # 2048 B per FC1 row
FC1_SF = HIDDEN // 16  # 256 scales per FC1 row
FC1_CHUNKS = 2  # 4 col-blocks/CTA = 2 chunks of 2 slots
FC2_TILES = 8  # 1024 / 128 = 8 output tiles per CTA
SLOT = 18432  # 16 KiB weights + 2 KiB scales (4 tiles)
BIG = 2 * SLOT  # 36,864 B = 1 ring chunk (both FC1 and FC2!)
FC2_RECORD = BIG  # 36,864 B per (expert, quarter, CTA)
RING = 4
LOOKAHEAD = 2
H_BUFS = LOOKAHEAD + 1  # 3
REQ_ROWS = 4
H_BUF = 768  # 256 B h-image + 512 B scale atom

THREADS = 288  # 9 warps = exact match for NUM_EXPERTS = 288!
RECV_BUFS = 4
X_SLOTS = 2
X_BYTES = 4096  # 32 K-cores x 8 rows x 16 B
XSF_BYTES = 2048  # 16 scale-blocks x 128 B
X_SLOT_STRIDE = X_BYTES + XSF_BYTES  # 6144 B (1024-byte aligned)
MAX_TILES = 256  # max M*top_k = 32*8 = 256

# Shared memory layout (1024-byte aligned base, total ~204.5 KiB <= 227 KiB)
OFF_RING = 0  # 4 * 36864 = 147,456 B (also startup pack scratch)
OFF_X = OFF_RING + RING * BIG  # 2 * 6144 = 12,288 B
OFF_RECV = OFF_X + X_SLOTS * X_SLOT_STRIDE  # 4 * 3 * 128 * 16 = 24,576 B
OFF_H = OFF_RECV + RECV_BUFS * 3 * 128 * 16  # 3 * 768 = 2,304 B
OFF_TILE_E = OFF_H + H_BUFS * H_BUF  # 256 * 4 = 1,024 B
OFF_TILE_TOK = OFF_TILE_E + MAX_TILES * 4  # 256 * 32 = 8,192 B
OFF_TILE_W = OFF_TILE_TOK + MAX_TILES * 32  # 256 * 32 = 8,192 B
OFF_MISC = OFF_TILE_W + MAX_TILES * 32

# Startup pack & fused-route scratch overlaid inside OFF_RING (before any TMA starts!)
PACK_MASK = 0  # 288 * 4 = 1,152 B
PACK_W = 1152  # 288 * 32 * 4 = 36,864 B
PACK_WSUM = PACK_W + 36864  # 9 * 4 = 36 B (padded to 64 B)
PACK_WBASE = PACK_WSUM + 64  # 9 * 4 = 36 B (padded to 64 B)
ROUTE_IDS = PACK_WBASE + 64  # 32 * 8 * 4 = 1,024 B (disjoint from PACK_*)
ROUTE_WTS = ROUTE_IDS + 1024  # 32 * 8 * 4 = 1,024 B (total 40 KiB << 144 KiB OFF_RING)

# Barriers & metadata inside OFF_MISC
B_FULL = 0
B_EMPTY = B_FULL + RING * 8
B_SFA_FULL = B_EMPTY + RING * 8
B_XREADY = B_SFA_FULL + RING * 8
B_XFREE = B_XREADY + X_SLOTS * 8
B_SFX_FREE = B_XFREE + X_SLOTS * 8
B_SFX_READY = B_SFX_FREE + 8
B_ACC1_FULL = B_SFX_READY + X_SLOTS * 8
B_ACC1_EMPTY = B_ACC1_FULL + 2 * 8
B_HREADY = B_ACC1_EMPTY + 2 * 8
B_SFH_READY = B_HREADY + H_BUFS * 8
B_ACC2_FULL = B_SFH_READY + H_BUFS * 8
B_ACC2_EMPTY = B_ACC2_FULL + 2 * 8
B_PRECV = B_ACC2_EMPTY + 2 * 8
B_CONSUMED = B_PRECV + RECV_BUFS * 8
B_PFREE = B_CONSUMED + RECV_BUFS * 8
M_TMEM = B_PFREE + RECV_BUFS * 8
M_NTILES = M_TMEM + 4
M_NBLOCKS = M_NTILES + 4
M_NUNITS = M_NBLOCKS + 4
MISC_BYTES = ((M_NUNITS + 4 + 127) // 128) * 128
SMEM_BYTES = OFF_MISC + MISC_BYTES  # ~204.5 KiB <= 227 KiB

# TMEM column layout (total 352 <= 512 cols, all 16-col aligned)
T_ACC1 = 0  # 2 * 8 = 16 (0..15)
T_ACC2_A = 16  # 8 * 8 = 64 (16..79)
T_ACC2_B = 80  # 8 * 8 = 64 (80..143)
T_SFB_X = 144  # 16 * 4 = 64 (144..207)
T_SFB_H = 208  # 3 * 4 = 12 (208..219, pad to 224)
T_SFA = 224  # 4 * 32 = 128 (224..351)

IDESC_NVF4 = P.idesc_nvf4(128, 8)

# tcgen05 burst tables
FC1_MMAS = tuple(
    (
        0,
        16384 * h2 + 32 * kk,
        256 * (4 * h2 + kk),
        16 * h2 + 4 * kk,
        4 * (4 * h2 + kk),
        "first" if h2 == kk == 0 else 1,
        0,
    )
    for h2 in range(2)
    for kk in range(4)
)
FC2_MMAS_ACC = tuple(
    (8 * (4 * h2 + t), SLOT * h2 + 4096 * t, 0, 16 * h2 + 4 * t, 0, "first", 0)
    for h2 in range(2)
    for t in range(4)
)
FC1_CPS = tuple(
    (16 * h2 + 4 * kk, 2048 * h2 + 512 * kk, 0) for h2 in range(2) for kk in range(4)
)
FC2_CPS = tuple(
    (16 * h2 + 4 * kk, SLOT * h2 + 512 * kk, 0) for h2 in range(2) for kk in range(4)
)
X_CPS = tuple((4 * q, 128 * q, 0) for q in range(4))
H_CPS = ((0, 0, 0),)


class Nvfp4MoeSmallM_Flash:
    """Persistent SM103 NVFP4 MoE for GLM-5.3-Flash (E=288, H=4096, M <= 32).

    Parameters:
      inter: per-rank intermediate size (256=TP8, 512=TP4, 1024=TP2)
      q_acc: consecutive quarters accumulated per cluster block in TMEM before
             atomic FP32 flush (must divide inter // 64)
      swiglu_limit: exact SwiGLU clamp (10.0 for GLM-5.3-Flash; <=0 disables)
      pre: number of FC1 chunks pre-issued for unit 0 (1 or 2)
    """

    def __init__(
        self,
        inter: int = 512,
        q_acc: int = 2,
        swiglu_limit: float = SWIGLU_LIMIT,
        pre: int = 2,
        fused_route: bool = False,
        logits_bf16: bool = True,
        bias_bf16: bool = False,
    ):
        if inter % 64 != 0 or inter <= 0:
            raise ValueError(f"inter must be positive multiple of 64, got {inter}")
        quarters = inter // 64
        if q_acc not in (1, 2, 4, 8, 16) or (quarters % q_acc) != 0:
            raise ValueError(f"q_acc {q_acc} must divide quarters {quarters}")
        if pre not in (1, 2):
            raise ValueError(f"pre must be 1 or 2 for H=4096 (2 FC1 chunks), got {pre}")
        self.inter = int(inter)
        self.quarters = int(quarters)
        self.q_acc = int(q_acc)
        self.q_groups = self.quarters // self.q_acc
        self.swiglu_limit = float(swiglu_limit)
        self.pre = int(pre)
        self.fused_route = bool(fused_route)
        self.logits_bf16 = bool(logits_bf16)
        self.bias_bf16 = bool(bias_bf16)
        self.fc1_rows = 128 * self.quarters
        self.sf13_per_expert = self.fc1_rows * FC1_SF

    def knobs(self) -> dict:
        return {
            "inter": self.inter,
            "q_acc": self.q_acc,
            "swiglu_limit": self.swiglu_limit,
            "pre": self.pre,
            "fused_route": self.fused_route,
            "logits_bf16": self.logits_bf16,
            "bias_bf16": self.bias_bf16,
        }

    @cute.jit
    def route_in_smem(self, logits, bias, rscale, rows, base, warp, lane):
        """In-kernel top-8 routing (warps 0..7 -> rows in parallel) writing directly to
        SMEM base[0..1024) (ids) and base[1024..2048) (weights), reusing OFF_RING before
        TMA starts (0 extra SMEM bytes, eliminates standalone routing kernel launch!).
        """
        if warp < 8:
            for r_iter in cutlass.range(4, unroll=1):
                r = warp + 8 * r_iter
                if r < rows:
                    scores = []
                    keys = []
                    for j in cutlass.range_constexpr(PER_LANE):
                        idx = 32 * j + lane
                        if cutlass.const_expr(self.logits_bf16):
                            lv = P.bf16_to_f32(
                                P.ld_cg_u16(logits + Int64(r * NUM_EXPERTS + idx) * 2)
                            )
                        else:
                            lv = P.ld_cg_f32(logits + Int64(r * NUM_EXPERTS + idx) * 4)
                        if cutlass.const_expr(self.bias_bf16):
                            bv = P.bf16_to_f32(P.ld_nc_u16(bias + Int64(idx) * 2))
                        else:
                            bv = P.ld_nc_f32(bias + Int64(idx) * 4)
                        s = P.routing_sigmoid(lv)
                        scores.append(s)
                        keys.append(P.routing_key(s, bv))
                    chosen, mine, total = top8_rows_288(scores, keys, lane)
                    if lane < TOP_K:
                        slot = (r * TOP_K + lane) * 4
                        P.st_shared_u32(base + ROUTE_IDS + slot, Uint32(chosen))
                        P.st_shared_f32(
                            base + ROUTE_WTS + slot,
                            P.routing_weight(rscale, mine, total),
                        )

    @cute.jit
    def unit_tile_q(self, cl, nclusters, k):
        blk = k // self.q_acc
        ql = k % self.q_acc
        bg = cl + blk * nclusters
        ti = bg // self.q_groups
        qi = (bg % self.q_groups) * self.q_acc + ql
        return ti, qi, blk, ql

    @cute.jit
    def pack_in_smem(self, ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane):
        """Pack ids[rows, 8] + topw[rows, 8] into dense N=8 expert tiles in SMEM (~0.5 us).
        THREADS = 288 == NUM_EXPERTS, so 1 thread owns 1 expert across 9 warps!
        """
        P.st_shared_u32(base + PACK_MASK + tid * 4, Uint32(0))
        cute.arch.sync_threads()

        # Up to 32 * 8 = 256 pairs < 288 threads -> 1 thread per (row, slot)
        total_pairs = rows * TOP_K
        if tid < total_pairs:
            r = tid >> 3
            if cutlass.const_expr(self.fused_route):
                e = P.ld_shared_s32(base + ROUTE_IDS + tid * 4)
                w = P.ld_shared_f32(base + ROUTE_WTS + tid * 4)
            else:
                e = P.ld_cg_s32(ids + Int64(tid) * 4)
                w = P.ld_cg_f32(topw + Int64(tid) * 4)
            if Uint32(e) < Uint32(NUM_EXPERTS):
                P.atom_or_shared(base + PACK_MASK + e * 4, Uint32(1) << Uint32(r))
                P.st_shared_f32(base + PACK_W + (e * 32 + r) * 4, w)
        cute.arch.sync_threads()

        m = P.ld_shared_u32(base + PACK_MASK + tid * 4)
        cnt = P.popc(m)
        nt = (cnt + 7) >> 3
        val = nt
        for off in cutlass.range_constexpr(5):
            d = 1 << off
            up = cute.arch.shuffle_sync_up(val, d)
            if lane >= d:
                val = val + up
        if lane == 31:
            P.st_shared_u32(base + PACK_WSUM + warp * 4, Uint32(val))
        cute.arch.sync_threads()

        # Prefix sum across all 9 warps (d = 1, 2, 4, 8 -> lane 8 has total ntiles)
        if warp == 0:
            ws = Int32(0)
            if lane < 9:
                ws = Int32(P.ld_shared_u32(base + PACK_WSUM + lane * 4))
            winc = ws
            for off in cutlass.range_constexpr(4):
                d = 1 << off
                up = cute.arch.shuffle_sync_up(winc, d)
                if lane >= d:
                    winc = winc + up
            if lane < 9:
                P.st_shared_u32(base + PACK_WBASE + lane * 4, Uint32(winc - ws))
            if lane == 8:
                ntiles = winc
                total_b = ntiles * self.q_groups
                nblocks = Int32(0)
                if cl < total_b:
                    nblocks = (total_b - cl + nclusters - 1) // nclusters
                P.st_shared_u32(misc + M_NTILES, Uint32(ntiles))
                P.st_shared_u32(misc + M_NBLOCKS, Uint32(nblocks))
                P.st_shared_u32(misc + M_NUNITS, Uint32(nblocks * self.q_acc))
        cute.arch.sync_threads()

        wbase = Int32(P.ld_shared_u32(base + PACK_WBASE + warp * 4))
        t0 = wbase + val - nt
        for ti in cutlass.range(nt, unroll=1):
            t = t0 + ti
            if t < MAX_TILES:
                P.st_shared_u32(base + OFF_TILE_E + t * 4, Uint32(tid))
                tok_base = base + OFF_TILE_TOK + t * 32
                w_base = base + OFF_TILE_W + t * 32
                for k in cutlass.range_constexpr(8):
                    idx = ti * 8 + k
                    if idx < cnt:
                        rr = P.fns(m, Uint32(0), Int32(idx + 1))
                        wv = P.ld_shared_f32(base + PACK_W + (tid * 32 + rr) * 4)
                        P.st_shared_u32(tok_base + k * 4, Uint32(rr))
                        P.st_shared_f32(w_base + k * 4, wv)
                    else:
                        P.st_shared_u32(tok_base + k * 4, Uint32(0xFFFFFFFF))
                        P.st_shared_f32(w_base + k * 4, Float32(0.0))
        cute.arch.sync_threads()

    @cute.jit
    def fc1_chunk(self, tmap_ptr, sf13, dst, expert, quarter, crank, c, bar, policy):
        """Load 1 of 2 FC1 chunks (32 KiB weights + 4 KiB scales) for H=4096."""
        P.tma_load_3d(
            dst,
            tmap_ptr,
            0,
            expert * self.fc1_rows + 128 * quarter,
            crank * 4 + 2 * c,
            bar,
            policy,
        )
        src = (
            sf13
            + Int64(expert) * self.sf13_per_expert
            + Int64(64 * quarter + 16 * crank + 8 * c) * 512
        )
        P.bulk_copy_g2s(dst + 32768, src, 4096, bar, policy)

    @cute.jit
    def ring_tail(self, misc, it):
        first = it - RING
        if first < 0:
            first = Int32(0)
        for c in cutlass.range(first, it, unroll=1):
            P.mbarrier_wait_parity(misc + B_EMPTY + 8 * (c % RING), (c // RING) & 1)

    @cute.jit
    def routed_h(self, acc, g1, gs2, r0, hbuf, qd, lane):
        """Exact SwiGLU (with optional swiglu_limit=10.0) + NVFP4 block-16 quant in registers."""
        gate = (lane & 8) != 0
        hv = []
        am = []
        for n in cutlass.range_constexpr(REQ_ROWS):
            mine = P.mul_f32(g1, acc[n])
            up = cute.arch.shuffle_sync_bfly(mine, 8)
            if cutlass.const_expr(self.swiglu_limit > 0.0):
                lim = Float32(self.swiglu_limit)
                nlim = Float32(-self.swiglu_limit)
                g_val = P.min_f32(mine, lim)
                u_val = P.max_f32(P.min_f32(up, lim), nlim)
                h = P.mul_f32(P.silu_fast(g_val), u_val)
            else:
                h = P.mul_f32(P.silu_fast(mine), up)
            hv.append(h)
            a = Float32(0.0)
            if gate:
                a = P.abs_f32(h)
            am.append(a)
        for n in cutlass.range_constexpr(REQ_ROWS):
            for off in (16, 4, 2, 1):
                am[n] = P.max_f32(am[n], cute.arch.shuffle_sync_bfly(am[n], off))
        hq = []
        sfb = []
        for n in cutlass.range_constexpr(REQ_ROWS):
            osc, sf = P.nvfp4_block_scale(am[n], gs2)
            hq.append(P.mul_f32(hv[n], osc))
            sfb.append(sf)
        wbase = (lane >> 2) & 1
        words = []
        for n in cutlass.range_constexpr(REQ_ROWS):
            q = [
                cute.arch.shuffle_sync(hq[n], 8 + 4 * wbase + (kk >> 1) + 16 * (kk & 1))
                for kk in range(8)
            ]
            words.append(P.e2m1x8(*q))
        for n in cutlass.range_constexpr(REQ_ROWS):
            r = r0 + n
            if (lane == 8) | (lane == 12):
                off = Int32(0)
                if lane == 12:
                    off = Int32(4)
                P.st_shared_u32(
                    hbuf + (qd >> 1) * 128 + r * 16 + (qd & 1) * 8 + off, words[n]
                )
            if lane == 8:
                P.st_shared_b8(hbuf + 256 + r * 16 + qd, sfb[n])

    # ------------------------------------------------------------ warp 0: TMA producer
    @cute.jit
    def producer_warp(
        self,
        tmap_ptr,
        sf13,
        fc2pack,
        base,
        misc,
        crank,
        cl,
        nclusters,
        nunits,
        lane,
    ):
        policy = P.l2_policy("evict_first")
        if (lane == 0) & (nunits > 0):
            t0, q0, _, _ = self.unit_tile_q(cl, nclusters, Int32(0))
            e0 = P.ld_shared_s32(base + OFF_TILE_E + t0 * 4)
            npre = 2 if cutlass.const_expr(self.pre == 2) else 1
            for c in cutlass.range_constexpr(npre):
                P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * c, BIG)
                self.fc1_chunk(
                    tmap_ptr,
                    sf13,
                    base + OFF_RING + c * BIG,
                    e0,
                    q0,
                    crank,
                    c,
                    misc + B_FULL + 8 * c,
                    policy,
                )
            pre0 = Int32(npre)
            it = Int32(npre)

            for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
                for part in cutlass.range_constexpr(2):
                    i = k if part == 0 else k - LOOKAHEAD
                    if (i >= 0) & (i < nunits):
                        ti, qi, _, _ = self.unit_tile_q(cl, nclusters, i)
                        ei = P.ld_shared_s32(base + OFF_TILE_E + ti * 4)
                        if cutlass.const_expr(part == 0):
                            c0 = Int32(0)
                            if i == 0:
                                c0 = pre0
                            for c in cutlass.range(c0, FC1_CHUNKS, unroll=1):
                                s = it % RING
                                if it >= RING:
                                    P.mbarrier_wait_parity(
                                        misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                    )
                                P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                                self.fc1_chunk(
                                    tmap_ptr,
                                    sf13,
                                    base + OFF_RING + s * BIG,
                                    ei,
                                    qi,
                                    crank,
                                    c,
                                    misc + B_FULL + 8 * s,
                                    policy,
                                )
                                it = it + 1
                        else:
                            # FC2 = 1 single BIG chunk (8 tiles = 36,864 B)
                            src2 = (
                                fc2pack
                                + (
                                    (Int64(ei) * self.quarters + Int64(qi)) * 4
                                    + Int64(crank)
                                )
                                * FC2_RECORD
                            )
                            s = it % RING
                            if it >= RING:
                                P.mbarrier_wait_parity(
                                    misc + B_EMPTY + 8 * s, ((it // RING) - 1) & 1
                                )
                            P.mbarrier_arrive_expect_tx(misc + B_FULL + 8 * s, BIG)
                            P.bulk_copy_g2s(
                                base + OFF_RING + s * BIG,
                                src2,
                                BIG,
                                misc + B_FULL + 8 * s,
                                policy,
                            )
                            it = it + 1
            self.ring_tail(misc, it)
        cute.arch.sync_warp()

    # ------------------------------------------------------------ warp 1: MMA issue
    @cute.jit
    def mma_warp(self, base, misc, tm, nunits):
        lead = P.elect_leader()
        s_ring = base + OFF_RING
        it = Int32(0)

        for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
            if k < nunits:
                b = k & 1
                blk = k // self.q_acc
                ql = k % self.q_acc
                xb = blk & 1
                if k >= 2:
                    P.mbarrier_wait_parity(
                        misc + B_ACC1_EMPTY + 8 * b, ((k >> 1) - 1) & 1
                    )
                    P.tc_fence_after()
                if ql == 0:
                    P.mbarrier_wait_parity(
                        misc + B_SFX_READY + 8 * xb, (blk >> 1) & 1
                    )
                    P.tc_fence_after()
                x_base = base + OFF_X + xb * X_SLOT_STRIDE
                for c in cutlass.range_constexpr(FC1_CHUNKS):
                    s = it % RING
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    P.mbarrier_wait_parity(misc + B_SFA_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    a0 = P.smem_desc(s_ring + s * BIG, 16, 1024, 2)
                    b0 = P.smem_desc(x_base + 2048 * c, 128, 1024, 0)
                    P.tc_burst(
                        lead,
                        tm + T_ACC1 + 8 * b,
                        a0,
                        b0,
                        tm + T_SFA + 32 * s,
                        tm + T_SFB_X + 32 * c,
                        Int32(c != 0),
                        0,
                        misc + B_EMPTY + 8 * s,
                        0,
                        0,
                        mmas=FC1_MMAS,
                        block_scaled=True,
                        idesc=IDESC_NVF4,
                    )
                    cute.arch.sync_warp()
                    it = it + 1
                P.tc_commit(lead, misc + B_ACC1_FULL + 8 * b)
                if ql == self.q_acc - 1:
                    P.tc_commit(lead, misc + B_SFX_FREE)
                    P.tc_commit(lead, misc + B_XFREE + 8 * xb)
                cute.arch.sync_warp()

            if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                i = k - LOOKAHEAD
                iblk = i // self.q_acc
                iql = i % self.q_acc
                ab = iblk & 1
                if (iql == 0) & (iblk >= 2):
                    P.mbarrier_wait_parity(
                        misc + B_ACC2_EMPTY + 8 * ab, ((iblk >> 1) - 1) & 1
                    )
                    P.tc_fence_after()
                hb = i % H_BUFS
                P.mbarrier_wait_parity(misc + B_SFH_READY + 8 * hb, (i // H_BUFS) & 1)
                P.tc_fence_after()
                acc2_tm = tm + T_ACC2_A
                if ab != 0:
                    acc2_tm = tm + T_ACC2_B
                hb_desc = P.smem_desc(base + OFF_H + H_BUF * hb, 128, 256, 0)
                acc_flag = Int32(iql != 0)
                s = it % RING
                P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                P.mbarrier_wait_parity(misc + B_SFA_FULL + 8 * s, (it // RING) & 1)
                P.tc_fence_after()
                a0 = P.smem_desc(s_ring + s * BIG, 128, 256, 0)
                P.tc_burst(
                    lead,
                    acc2_tm,
                    a0,
                    hb_desc,
                    tm + T_SFA + 32 * s,
                    tm + T_SFB_H + 4 * hb,
                    acc_flag,
                    0,
                    misc + B_EMPTY + 8 * s,
                    0,
                    0,
                    mmas=FC2_MMAS_ACC,
                    block_scaled=True,
                    idesc=IDESC_NVF4,
                )
                cute.arch.sync_warp()
                it = it + 1
                if iql == self.q_acc - 1:
                    P.tc_commit(lead, misc + B_ACC2_FULL + 8 * ab)
                    cute.arch.sync_warp()

    # ------------------------------------------------------------ warp 6: scale factors
    @cute.jit
    def sf_warp(self, base, misc, tm, nunits):
        lead = P.elect_leader()
        s_ring = base + OFF_RING
        it = Int32(0)

        for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
            if k < nunits:
                blk = k // self.q_acc
                ql = k % self.q_acc
                xb = blk & 1
                if ql == 0:
                    if blk >= 1:
                        P.mbarrier_wait_parity(misc + B_SFX_FREE, (blk - 1) & 1)
                        P.tc_fence_after()
                    P.mbarrier_wait_parity(misc + B_XREADY + 8 * xb, (blk >> 1) & 1)
                    P.tc_fence_after()
                    xsf_base = base + OFF_X + xb * X_SLOT_STRIDE + X_BYTES
                    d0 = P.smem_desc(xsf_base, 0, 128, 0)
                    # 16 scale-blocks = 4 groups of 4 (64 TMEM cols)
                    for q in cutlass.range_constexpr(4):
                        P.tc_burst(
                            lead,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            tm + T_SFB_X + 16 * q,
                            d0 + Uint64(32 * q),
                            cps=X_CPS,
                            commit=False,
                        )
                    P.tc_commit(lead, misc + B_SFX_READY + 8 * xb)
                    cute.arch.sync_warp()

                for c in cutlass.range_constexpr(FC1_CHUNKS):
                    s = it % RING
                    P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                    P.tc_fence_after()
                    sd = P.smem_desc(s_ring + s * BIG + 32768, 0, 128, 0)
                    P.tc_burst(
                        lead,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        misc + B_SFA_FULL + 8 * s,
                        tm + T_SFA + 32 * s,
                        sd,
                        cps=FC1_CPS,
                        commit=True,
                    )
                    cute.arch.sync_warp()
                    it = it + 1

            if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                i = k - LOOKAHEAD
                hb = i % H_BUFS
                P.mbarrier_wait_parity(misc + B_HREADY + 8 * hb, (i // H_BUFS) & 1)
                P.tc_fence_after()
                hd = P.smem_desc(base + OFF_H + H_BUF * hb + 256, 0, 128, 0)
                P.tc_burst(
                    lead,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    misc + B_SFH_READY + 8 * hb,
                    tm + T_SFB_H + 4 * hb,
                    hd,
                    cps=H_CPS,
                    commit=True,
                )
                cute.arch.sync_warp()

                s = it % RING
                P.mbarrier_wait_parity(misc + B_FULL + 8 * s, (it // RING) & 1)
                P.tc_fence_after()
                sd = P.smem_desc(s_ring + s * BIG + 16384, 0, 128, 0)
                P.tc_burst(
                    lead,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    misc + B_SFA_FULL + 8 * s,
                    tm + T_SFA + 32 * s,
                    sd,
                    cps=FC2_CPS,
                    commit=True,
                )
                cute.arch.sync_warp()
                it = it + 1

    # ------------------------------------------------------------ warp 7: DSMEM release
    @cute.jit
    def release_warp(self, base, misc, crank, cl, nclusters, nblocks, lane):
        nex = Int32(0)
        for blk in cutlass.range(nblocks, unroll=1):
            ti = (cl + blk * nclusters) // self.q_groups
            t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + 4) * 4)
            per_q = Int32(1)
            if t4 >= 0:
                per_q = Int32(2)
            nex = nex + per_q * self.q_acc
        if nex > RECV_BUFS:
            for e in cutlass.range(nex - RECV_BUFS, unroll=1):
                p = e % RECV_BUFS
                P.mbarrier_wait_parity(misc + B_CONSUMED + 8 * p, (e // RECV_BUFS) & 1)
                if (lane < CLUSTER) & (lane != crank):
                    P.mbarrier_arrive_remote(
                        P.mapa_shared_cluster(misc + B_PFREE + 8 * p, lane)
                    )
        cute.arch.sync_warp()

    # ------------------------------------------------------------ warp 8: L2 X gather
    @cute.jit
    def x_gather_warp(
        self, x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
    ):
        n = lane & 7
        g4 = lane >> 3
        zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        for blk in cutlass.range(nblocks, unroll=1):
            xb = blk & 1
            if blk >= 2:
                P.mbarrier_wait_parity(misc + B_XFREE + 8 * xb, ((blk >> 1) - 1) & 1)
            ti = (cl + blk * nclusters) // self.q_groups
            tok = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + n) * 4)
            x_dst = base + OFF_X + xb * X_SLOT_STRIDE
            xsf_dst = x_dst + X_BYTES

            if tok >= 0:
                fp4_row = x_fp4 + Int64(tok) * FC1_BYTES + Int64(crank) * (K_CTA // 2)
                sf_row = x_sf + Int64(tok) * FC1_SF + Int64(crank) * (K_CTA // 16)
                # 32 K-cores = 8 iterations x 4 lanes
                for j in cutlass.range_constexpr(8):
                    k2 = g4 + 4 * j
                    v4 = P.ld_cg_v4_u32(fp4_row + Int64(k2) * 16)
                    P.st_shared_v4(x_dst + k2 * 128 + n * 16, v4)
                # 16 scale-blocks = 4 iterations x 4 lanes
                for j in cutlass.range_constexpr(4):
                    k4 = g4 + 4 * j
                    w = Uint32(P.ld_cg_s32(sf_row + Int64(k4) * 4))
                    P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, w)
            else:
                for j in cutlass.range_constexpr(8):
                    k2 = g4 + 4 * j
                    P.st_shared_v4(x_dst + k2 * 128 + n * 16, zero4)
                for j in cutlass.range_constexpr(4):
                    k4 = g4 + 4 * j
                    P.st_shared_u32(xsf_dst + k4 * 128 + n * 16, Uint32(0))

            P.fence_proxy_async_shared_cta()
            cute.arch.sync_warp()
            if lane == 0:
                P.mbarrier_arrive(misc + B_XREADY + 8 * xb)

    # ------------------------------------------------------------ warps 2..5: epilogue
    @cute.jit
    def epilogue_warps(
        self,
        g1a,
        g2a,
        gs2,
        out_fp32,
        base,
        misc,
        tm,
        crank,
        cl,
        nclusters,
        nblocks,
        nunits,
        et,
        lane,
    ):
        qd = (et >> 5) ^ 2
        row = qd * 32 + lane
        lane_base = tm + Int32(32 * qd) * 65536
        recv = base + OFF_RECV

        nex = Int32(0)
        for blk in cutlass.range(nblocks, unroll=1):
            ti = (cl + blk * nclusters) // self.q_groups
            t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + 4) * 4)
            per_q = Int32(1)
            if t4 >= 0:
                per_q = Int32(2)
            nex = nex + per_q * self.q_acc

        ex = Int32(0)
        for k in cutlass.range(nunits + LOOKAHEAD, unroll=1):
            if k < nunits:
                b = k & 1
                tk, _, _, _ = self.unit_tile_q(cl, nclusters, k)
                ek = P.ld_shared_s32(base + OFF_TILE_E + tk * 4)
                t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (tk * 8 + 4) * 4)
                ng = Int32(1)
                if t4 >= 0:
                    ng = Int32(2)
                if et == 0:
                    P.mbarrier_arrive_expect_tx(
                        misc + B_PRECV + 8 * (ex % RECV_BUFS),
                        3 * 128 * 16,
                        ".relaxed.cluster",
                    )
                    if ng == 2:
                        P.mbarrier_arrive_expect_tx(
                            misc + B_PRECV + 8 * ((ex + 1) % RECV_BUFS),
                            3 * 128 * 16,
                            ".relaxed.cluster",
                        )
                P.mbarrier_wait_parity(misc + B_ACC1_FULL + 8 * b, (k >> 1) & 1)
                P.tc_fence_after()
                va, vb = P.tmem_load4_pair(
                    lane_base + T_ACC1 + 8 * b,
                    lane_base + T_ACC1 + 8 * b + 4,
                    Int32(ng == 2),
                )
                P.tc_fence_before()
                cute.arch.sync_warp()
                if lane == 0:
                    P.mbarrier_arrive(misc + B_ACC1_EMPTY + 8 * b)

                g1 = P.ld_cg_f32(g1a + Int64(ek) * 4)
                gs2_e = P.ld_cg_f32(gs2 + Int64(ek) * 4)
                for gi in cutlass.range(ng, unroll=1):
                    v0, v1, v2, v3 = va
                    if gi != 0:
                        v0, v1, v2, v3 = vb
                    e = ex + gi
                    p = e % RECV_BUFS
                    use = e // RECV_BUFS
                    if use >= 1:
                        P.mbarrier_wait_parity(
                            misc + B_PFREE + 8 * p, (use - 1) & 1, ".acquire.cluster"
                        )
                    lbar = misc + B_PRECV + 8 * p
                    for pr in cutlass.range_constexpr(CLUSTER):
                        if crank != pr:
                            sslot = crank
                            if crank > pr:
                                sslot = crank - 1
                            laddr = recv + ((p * 3 + sslot) * 128 + row) * 16
                            P.st_async_v4_f32(
                                P.mapa_shared_cluster(laddr, pr),
                                P.mapa_shared_cluster(lbar, pr),
                                v0,
                                v1,
                                v2,
                                v3,
                            )
                    P.mbarrier_wait_parity(
                        misc + B_PRECV + 8 * p, use & 1, ".acquire.cluster"
                    )
                    acc = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    for src in cutlass.range_constexpr(CLUSTER):
                        p0, p1, p2, p3 = v0, v1, v2, v3
                        if crank != src:
                            rslot = Int32(src)
                            if src > crank:
                                rslot = Int32(src - 1)
                            p0, p1, p2, p3 = P.ld_shared_v4_f32(
                                recv + ((p * 3 + rslot) * 128 + row) * 16
                            )
                        acc = [
                            P.add_f32(acc[0], p0),
                            P.add_f32(acc[1], p1),
                            P.add_f32(acc[2], p2),
                            P.add_f32(acc[3], p3),
                        ]
                    cute.arch.sync_warp()
                    cute.arch.barrier(barrier_id=3 + qd, number_of_threads=32)
                    if (lane == 0) & (e + RECV_BUFS < nex):
                        P.mbarrier_arrive(misc + B_CONSUMED + 8 * p)
                    self.routed_h(
                        acc,
                        g1,
                        gs2_e,
                        REQ_ROWS * gi,
                        base + OFF_H + H_BUF * (k % H_BUFS),
                        qd,
                        lane,
                    )
                ex = ex + ng
                P.fence_proxy_async_shared_cta()
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=3 + qd, number_of_threads=32)
                if lane == 0:
                    P.mbarrier_arrive(misc + B_HREADY + 8 * (k % H_BUFS))

            if (k >= LOOKAHEAD) & (k - LOOKAHEAD < nunits):
                i = k - LOOKAHEAD
                iblk = i // self.q_acc
                iql = i % self.q_acc
                if iql == self.q_acc - 1:
                    ab = iblk & 1
                    P.mbarrier_wait_parity(misc + B_ACC2_FULL + 8 * ab, (iblk >> 1) & 1)
                    P.tc_fence_after()
                    P.fence_proxy_async_shared_cta()
                    acc2 = lane_base + T_ACC2_A
                    if ab != 0:
                        acc2 = lane_base + T_ACC2_B
                    ti, _, _, _ = self.unit_tile_q(cl, nclusters, i)
                    ei = P.ld_shared_s32(base + OFF_TILE_E + ti * 4)
                    g2 = P.ld_cg_f32(g2a + Int64(ei) * 4)
                    t4 = P.ld_shared_s32(base + OFF_TILE_TOK + (ti * 8 + 4) * 4)
                    ng = Int32(1)
                    if t4 >= 0:
                        ng = Int32(2)
                    for gi in cutlass.range(ng, unroll=1):
                        d = P.tmem_load4x8(acc2 + 4 * gi)
                        if gi == ng - 1:
                            P.tc_fence_before()
                            cute.arch.sync_warp()
                            if lane == 0:
                                P.mbarrier_arrive(misc + B_ACC2_EMPTY + 8 * ab)
                        for n in cutlass.range_constexpr(REQ_ROWS):
                            idx = ti * 8 + 4 * gi + n
                            tok = P.ld_shared_s32(base + OFF_TILE_TOK + idx * 4)
                            if tok >= 0:
                                w = P.ld_shared_f32(base + OFF_TILE_W + idx * 4)
                                s = P.mul_f32(w, g2)
                                q = (
                                    out_fp32
                                    + (Int64(tok) * HIDDEN + K_CTA * crank + row) * 4
                                )
                                for t in cutlass.range_constexpr(FC2_TILES):
                                    P.red_global_add_f32(
                                        q + 512 * t,
                                        P.mul_f32(s, d[4 * t + n]),
                                    )

    # ---------------------------------------------------------------------- entry points
    @cute.jit
    def __call__(
        self,
        w13: Int64,
        x_fp4: Int64,
        x_sf: Int64,
        ids: Int64,
        topw: Int64,
        g1a: Int64,
        g2a: Int64,
        gs2: Int64,
        rscale: Float32,
        rows: Int32,
        out_fp32: Int64,
        sf13: Int64,
        fc2pack: Int64,
        nclusters: Int32,
        stream: cuda.CUstream,
    ):
        tmap = create_tensor_map_tiled(
            w13,
            Uint8,
            [128, NUM_EXPERTS * self.fc1_rows, 16],
            [FC1_BYTES // 16, 128 // 16],
            [128, 128, 2],
            swizzle=TensorMapSwizzle.s128b,
            l2_promotion=TensorMapL2Promotion.l2_256b,
        )
        self.kernel(
            tmap,
            x_fp4,
            x_sf,
            ids,
            topw,
            g1a,
            g2a,
            gs2,
            rscale,
            rows,
            out_fp32,
            sf13,
            fc2pack,
            nclusters,
        ).launch(
            grid=[CLUSTER * nclusters, 1, 1],
            block=[THREADS, 1, 1],
            cluster=[CLUSTER, 1, 1],
            max_number_threads=[THREADS, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        tmap: cutlass.GridConstant[TensorMap],
        x_fp4: Int64,
        x_sf: Int64,
        ids: Int64,
        topw: Int64,
        g1a: Int64,
        g2a: Int64,
        gs2: Int64,
        rscale: Float32,
        rows: Int32,
        out_fp32: Int64,
        sf13: Int64,
        fc2pack: Int64,
        nclusters: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        warp = tid >> 5
        lane = tid & 31
        crank = Int32(cute.arch.block_idx_in_cluster())
        cl = block // CLUSTER
        P.trap_if(Int32(cute.arch.cluster_size() != CLUSTER))
        P.pdl_launch_dependents()

        sm = SmemAllocator().allocate_tensor(Uint8, cute.make_layout(SMEM_BYTES), 1024)
        base = Int32(sm.iterator.toint())
        misc = base + OFF_MISC

        # Init barriers, TMEM, zero XSF & H BEFORE pdl_wait -> overlaps with routing!
        if tid == 0:
            for s in cutlass.range_constexpr(RING):
                P.mbarrier_init(misc + B_FULL + 8 * s, 1)
                P.mbarrier_init(misc + B_EMPTY + 8 * s, 1)
                P.mbarrier_init(misc + B_SFA_FULL + 8 * s, 1)
            for s in cutlass.range_constexpr(X_SLOTS):
                P.mbarrier_init(misc + B_XREADY + 8 * s, 1)
                P.mbarrier_init(misc + B_XFREE + 8 * s, 1)
                P.mbarrier_init(misc + B_SFX_READY + 8 * s, 1)
            P.mbarrier_init(misc + B_SFX_FREE, 1)
            for s in cutlass.range_constexpr(2):
                P.mbarrier_init(misc + B_ACC1_FULL + 8 * s, 1)
                P.mbarrier_init(misc + B_ACC1_EMPTY + 8 * s, 4)
                P.mbarrier_init(misc + B_ACC2_FULL + 8 * s, 1)
                P.mbarrier_init(misc + B_ACC2_EMPTY + 8 * s, 4)
            for s in cutlass.range_constexpr(H_BUFS):
                P.mbarrier_init(misc + B_HREADY + 8 * s, 4)
                P.mbarrier_init(misc + B_SFH_READY + 8 * s, 1)
            for s in cutlass.range_constexpr(RECV_BUFS):
                P.mbarrier_init(misc + B_PRECV + 8 * s, 1)
                P.mbarrier_init(misc + B_CONSUMED + 8 * s, 4)
                P.mbarrier_init(misc + B_PFREE + 8 * s, CLUSTER - 1)
            P.fence_mbarrier_init_release_cluster()
        if warp == 1:
            P.tmem_alloc(misc + M_TMEM, 512)
        if warp == 8:
            zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            for s in cutlass.range_constexpr(X_SLOTS):
                xsf_base = base + OFF_X + s * X_SLOT_STRIDE + X_BYTES
                for i in cutlass.range(lane, XSF_BYTES // 16, 32, unroll=1):
                    P.st_shared_v4(xsf_base + 16 * i, zero)
        if (warp >= 2) & (warp <= 5):
            zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            et = tid - 64
            for i in cutlass.range(et, H_BUFS * H_BUF // 16, 128, unroll=1):
                P.st_shared_v4(base + OFF_H + 16 * i, zero)

        P.tc_fence_before()
        cute.arch.sync_threads()
        P.tc_fence_after()

        P.pdl_wait()
        if cutlass.const_expr(self.fused_route):
            self.route_in_smem(ids, topw, rscale, rows, base, warp, lane)
        self.pack_in_smem(ids, topw, rows, base, misc, cl, nclusters, tid, warp, lane)

        cute.arch.cluster_arrive_relaxed(aligned=True)
        cute.arch.cluster_wait()

        tm = Int32(P.ld_shared_u32(misc + M_TMEM))
        nblocks = Int32(P.ld_shared_u32(misc + M_NBLOCKS))
        nunits = Int32(P.ld_shared_u32(misc + M_NUNITS))

        if warp == 0:
            self.producer_warp(
                tmap.get_ptr().toint(),
                sf13,
                fc2pack,
                base,
                misc,
                crank,
                cl,
                nclusters,
                nunits,
                lane,
            )
        elif warp == 1:
            self.mma_warp(base, misc, tm, nunits)
        elif (warp >= 2) & (warp <= 5):
            self.epilogue_warps(
                g1a,
                g2a,
                gs2,
                out_fp32,
                base,
                misc,
                tm,
                crank,
                cl,
                nclusters,
                nblocks,
                nunits,
                tid - 64,
                lane,
            )
        elif warp == 6:
            self.sf_warp(base, misc, tm, nunits)
        elif warp == 7:
            self.release_warp(base, misc, crank, cl, nclusters, nblocks, lane)
        elif warp == 8:
            self.x_gather_warp(
                x_fp4, x_sf, base, misc, crank, cl, nclusters, nblocks, lane
            )

        P.tc_fence_before()
        cute.arch.sync_threads()
        P.tc_fence_after()
        if warp == 1:
            P.tmem_free(tm, 512)
        cute.arch.cluster_arrive(aligned=True)
        cute.arch.cluster_wait()


class Fp32ZeroToBf16:
    """Standalone PDL finalizer: reads out_fp32[M, 4096], rounds to BF16 out[M, 4096],
    optionally adds BF16 shared_out, and zeroes out_fp32 in-place (zero cudaMemset!)."""

    def __init__(self, add_shared: bool = False):
        self.add_shared = bool(add_shared)

    @cute.jit
    def __call__(
        self,
        out_fp32: Int64,
        shared_bf16: Int64,
        out_bf16: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        # 4 CTAs/row x 256 threads x 4 elems = 4096 cols/row
        self.kernel(out_fp32, shared_bf16, out_bf16, rows).launch(
            grid=[rows * 4, 1, 1],
            block=[256, 1, 1],
            max_number_threads=[256, 1, 1],
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        out_fp32: Int64,
        shared_bf16: Int64,
        out_bf16: Int64,
        rows: Int32,
    ):
        P.pdl_launch_dependents()
        P.pdl_wait()
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        vec_idx = bid * 256 + tid  # 4 elems per thread
        if vec_idx < rows * (HIDDEN // 4):
            f32_addr = out_fp32 + Int64(vec_idx) * 16
            bf16_addr = out_bf16 + Int64(vec_idx) * 8
            v0, v1, v2, v3 = P.ld_cg_v4_f32(f32_addr)
            P.st_global_v4_u32(
                f32_addr, (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            )
            if cutlass.const_expr(self.add_shared):
                s01, s23 = P.ld_cg_v2_u32(shared_bf16 + Int64(vec_idx) * 8)
                a0, a1 = P.bf16x2_unpack(s01)
                a2, a3 = P.bf16x2_unpack(s23)
                v0 = P.add_f32(v0, a0)
                v1 = P.add_f32(v1, a1)
                v2 = P.add_f32(v2, a2)
                v3 = P.add_f32(v3, a3)
            p0 = P.cvt_rn_bf16x2_f32(v0, v1)
            p1 = P.cvt_rn_bf16x2_f32(v2, v3)
            P.st_global_v2_u32(bf16_addr, p0, p1)
