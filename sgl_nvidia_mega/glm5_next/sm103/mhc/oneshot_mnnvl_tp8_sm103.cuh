// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// TP8 MNNVL: 8-Rank Cross-Tray NVLink/NVSwitch Fused 1-Shot AllReduce
// + Single-Pass mHC Boundary (+ Deferred MoE Finalize + Shared-Add)
// AND Fused 8-Rank AR + (Optional Residual) + RMSNorm(4096) for GB300 SM103.
//
// Targets GLM-5.3-Flash NVFP4 low-latency TP8 (2 trays, M = 1..32):
//   H = 4096, hc_mult = 4 (K = 16384), MIX = 24, sinkhorn_iters = 20, BF16 IO.
//
// Three MNNVL transport modes supported via compile-time kMode:
//   kMode == 0 (MCAST_1SHOT):        1-shot NVSwitch hardware multicast sentinel push
//                                    (multimem.st.relaxed.sys -> 1 store/vec, poll 7 remote lanes)
//   kMode == 1 (UNICAST_1SHOT):      1-shot cyclic unicast MNNVL VMM sentinel push
//                                    (7 st.relaxed.sys writes to peer_bufs, poll 7 remote lanes)
//   kMode == 2 (MULTIMEM_LD_REDUCE): Hardware NVSwitch SHARP reduction
//                                    (local st + per-row multimem.red.release barrier +
//                                     vectorized bf16x2 multimem.ld_reduce with f32 accumulation)
//
// Ownership & progress invariants:
//   - All 4 rotating slots (0..3) are indexed by per-row monotonic `row_steps[t]`,
//     read via ld.acquire.gpu after PDL wait and advanced once by the winning CTA
//     via st.release.gpu before PDL trigger.
//   - Every vector h_vec in [0..511] of row t is covered by exactly one thread for all
//     kSplitsK in {4, 8, 16, 32}, so sentinel slot clearing is 100% invariant to dynamic
//     M / kSplitsK bucket transitions in CUDA graphs.
//   - In MULTIMEM_LD_REDUCE, arrival flags are per-row `row_flags[slot][t]` cleared by
//     CTA s == 0 at clear_slot = (step + 2) & 3, making it 100% invariant to dynamic
//     kSplitsK changes across CUDA-graph buckets.
//   - Every cross-GPU poll is bounded by `%globaltimer` (`deadline_ns` -> `__trap()`),
//     preventing silent hangs on multi-tray jobs.

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace oneshot_mnnvl_tp8 {

constexpr int kWorld = 8;
constexpr int kHidden = 4096;
constexpr int kHcMult = 4;
constexpr int kDimK = kHidden * kHcMult;  // 16384
constexpr int kMix = 24;
constexpr int kChannels = 25;
constexpr int kPartStride = 32;
constexpr int kRowVecs = kHidden / 8;     // 512 uint4s per row
constexpr uint32_t kSentU16 = 0x8000u;    // -0.0bf16 sentinel
constexpr uint32_t kSentU32 = 0x80008000u;
constexpr uint32_t kPollTimerStride = 16;

constexpr int kModeMcast1Shot = 0;
constexpr int kModeUnicast1Shot = 1;
constexpr int kModeMultimemLdReduce = 2;

// ============================================================================
// PTX primitives
// ============================================================================

__device__ __forceinline__ float div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sqrt_approx_ftz(float a) {
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float ex2_approx(float a) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float add_f32(float a, float b) {
    float r;
    asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sub_f32(float a, float b) {
    float r;
    asm("sub.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float mul_f32(float a, float b) {
    float r;
    asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float max_f32(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float bfly(float v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}

__device__ __forceinline__ float ld_global_cg_f1(const float* ptr) {
    float v;
    asm("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_cg_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_cg_f4(const float4* ptr) {
    float4 v;
    asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_nc_f4(const float* ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void st_sys_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ unsigned long long global_timer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    return t;
}

struct PollDeadline {
    unsigned long long start = 0;
    uint32_t iters = 0;
    __device__ __forceinline__ bool expired(unsigned long long limit_ns) {
        if ((++iters & (kPollTimerStride - 1)) != 0) return false;
        const unsigned long long now = global_timer_ns();
        if (start == 0) {
            start = now;
            return false;
        }
        return (now - start) > limit_ns;
    }
};

// Rotating-sentinel helpers
__device__ __forceinline__ uint32_t canon_bf16x2(uint32_t x) {
    uint32_t lo = x & 0x0000FFFFu;
    uint32_t hi = x & 0xFFFF0000u;
    lo = (lo == 0x00008000u) ? 0u : lo;
    hi = (hi == 0x80000000u) ? 0u : hi;
    return lo | hi;
}

__device__ __forceinline__ uint4 canon_u4(uint4 v) {
    return make_uint4(
        canon_bf16x2(v.x), canon_bf16x2(v.y), canon_bf16x2(v.z), canon_bf16x2(v.w));
}

__device__ __forceinline__ bool has_sentinel_u32(uint32_t x) {
    return ((x & 0x0000FFFFu) == kSentU16) || ((x >> 16) == kSentU16);
}

__device__ __forceinline__ bool has_sentinel_u4(uint4 v) {
    return has_sentinel_u32(v.x) || has_sentinel_u32(v.y) ||
           has_sentinel_u32(v.z) || has_sentinel_u32(v.w);
}

__device__ __forceinline__ void st_sys_u4(uint4* addr, uint4 val) {
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr)
                 : "memory");
}

__device__ __forceinline__ uint4 ld_sys_u4(const uint4* addr) {
    uint4 val;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(addr)
                 : "memory");
    return val;
}

__device__ __forceinline__ void multimem_st_sys_u4(uint4* mc_addr, uint4 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(mc_addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
#else
    st_sys_u4(mc_addr, val);
#endif
}

__device__ __forceinline__ uint4 multimem_ld_reduce_bf16_u4(const uint4* mc_addr) {
    uint4 val;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(mc_addr)
                 : "memory");
#else
    val = ld_sys_u4(mc_addr);
#endif
    return val;
}

__device__ __forceinline__ void multimem_red_release_add_u32(uint32_t* mc_addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;"
                 :
                 : "l"(mc_addr), "r"(val)
                 : "memory");
#else
    atomicAdd(mc_addr, val);
#endif
}

__device__ __forceinline__ void acc_u4_fp32(float acc[8], uint4 v) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        acc[2 * i + 0] += f.x;
        acc[2 * i + 1] += f.y;
    }
}

__device__ __forceinline__ uint4 pack_fp32_to_u4(const float acc[8]) {
    uint4 out;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o2[i] = __float22bfloat162_rn(make_float2(acc[2 * i + 0], acc[2 * i + 1]));
    }
    return out;
}

// Deferred MoE finalize + optional shared-expert add (matches moe_finalize_fuse_shared:
// FP32 FMA in k=0..top_k-1 order starting from 0, then FP32 add of shared, one RN round to BF16).
__device__ __forceinline__ uint4 compute_deferred_moe_u4(
    const __nv_bfloat16* __restrict__ moe_routed,
    const void* __restrict__ moe_weights,
    const int32_t* __restrict__ moe_perm_idx,
    const __nv_bfloat16* __restrict__ moe_shared,
    int moe_top_k,
    int moe_weights_fp32,
    int moe_weights_row_stride,
    int moe_perm_row_stride,
    int t,
    int h_vec,
    int64_t vec_off) {
    float local_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int row_w = t * moe_weights_row_stride;
    const int row_p = t * moe_perm_row_stride;

    if (moe_top_k == 8) {
        int pidx[8];
        float ew[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            pidx[e] = __ldg(moe_perm_idx + row_p + e);
            ew[e] = moe_weights_fp32
                ? __ldg(reinterpret_cast<const float*>(moe_weights) + row_w + e)
                : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(moe_weights) + row_w + e));
        }
        uint4 r_u4[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (pidx[e] >= 0) {
                const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                r_u4[e] = reinterpret_cast<const uint4*>(moe_routed)[r_vec_off];
            }
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (pidx[e] < 0) continue;
            const float w = ew[e];
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(r2[i]);
                local_acc[2 * i + 0] = fma_rn(f.x, w, local_acc[2 * i + 0]);
                local_acc[2 * i + 1] = fma_rn(f.y, w, local_acc[2 * i + 1]);
            }
        }
    } else {
        for (int e = 0; e < moe_top_k; ++e) {
            const int perm_idx = __ldg(moe_perm_idx + row_p + e);
            if (perm_idx < 0) continue;
            const float w = moe_weights_fp32
                ? __ldg(reinterpret_cast<const float*>(moe_weights) + row_w + e)
                : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(moe_weights) + row_w + e));
            const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
            const uint4 r_u4 = reinterpret_cast<const uint4*>(moe_routed)[r_vec_off];
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(r2[i]);
                local_acc[2 * i + 0] = fma_rn(f.x, w, local_acc[2 * i + 0]);
                local_acc[2 * i + 1] = fma_rn(f.y, w, local_acc[2 * i + 1]);
            }
        }
    }

    if (moe_shared != nullptr) {
        const uint4 sh_u4 = reinterpret_cast<const uint4*>(moe_shared)[vec_off];
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(s2[i]);
            local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], f.x);
            local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], f.y);
        }
    }
    return pack_fp32_to_u4(local_acc);
}

__device__ __forceinline__ uint4 compute_deferred_fp32_u4(
    float* __restrict__ moe_fp32,
    const __nv_bfloat16* __restrict__ moe_shared,
    int t,
    int h_off,
    int64_t vec_off) {
    float4* fp32_ptr = reinterpret_cast<float4*>(
        moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
    float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
    float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    fp32_ptr[0] = z4;
    fp32_ptr[1] = z4;
    float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
    if (moe_shared != nullptr) {
        const uint4 sh_u4 = reinterpret_cast<const uint4*>(moe_shared)[vec_off];
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 sf = __bfloat1622float2(s2[i]);
            local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
            local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
        }
    }
    return pack_fp32_to_u4(local_acc);
}

// ============================================================================
// Exact Sinkhorn-20 (16-lane half-warp)
// ============================================================================

template <int kSinkhornIters>
__device__ __forceinline__ float sinkhorn_16lane_core(
    int l16,
    const float* __restrict__ mix_row,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int global_row,
    bool valid,
    float* __restrict__ next_post_out,
    float* __restrict__ next_comb_out,
    float rms_eps,
    float hc_eps,
    float hc_post_mult) {
    const int k = l16 & 3;
    const int j = l16 >> 2;

    const float sq     = mix_row[24];
    const float a_pre  = mix_row[k];
    const float a_post = mix_row[4 + k];
    const float a_comb = mix_row[8 + j * 4 + k];

    constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
    constexpr float kNegLog2e = -1.44269502162933349609375f;
    constexpr float kLog2e    =  1.44269502162933349609375f;

    const float rsqrt_s = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, rms_eps)));
    const float s0 = __ldg(hc_scale + 0);
    const float s1 = __ldg(hc_scale + 1);
    const float s2 = __ldg(hc_scale + 2);

    float x_pre = fma_rn(mul_f32(a_pre, rsqrt_s), s0, __ldg(hc_base + k));
    const float pre = add_f32(div_full(1.0f, add_f32(ex2_approx(mul_f32(x_pre, kNegLog2e)), 1.0f)), hc_eps);

    float x_post = fma_rn(mul_f32(a_post, rsqrt_s), s1, __ldg(hc_base + 4 + k));
    float post = div_full(1.0f, add_f32(ex2_approx(mul_f32(x_post, kNegLog2e)), 1.0f));
    post = mul_f32(post, hc_post_mult);

    float c = fma_rn(mul_f32(a_comb, rsqrt_s), s2, __ldg(hc_base + 8 + j * 4 + k));

    float m = max_f32(c, bfly(c, 2));
    m = max_f32(m, bfly(m, 1));
    c = ex2_approx(mul_f32(sub_f32(c, m), kLog2e));

    float t = add_f32(c, bfly(c, 2));
    t = add_f32(t, bfly(t, 1));
    c = add_f32(div_full(c, t), hc_eps);

    t = add_f32(c, bfly(c, 8));
    t = add_f32(t, bfly(t, 4));
    c = div_full(c, add_f32(t, hc_eps));

    #pragma unroll 1
    for (int it = 1; it < kSinkhornIters; ++it) {
        t = add_f32(c, bfly(c, 2));
        t = add_f32(t, bfly(t, 1));
        c = div_full(c, add_f32(t, hc_eps));

        t = add_f32(c, bfly(c, 8));
        t = add_f32(t, bfly(t, 4));
        c = div_full(c, add_f32(t, hc_eps));
    }

    if (valid) {
        if (l16 < 4) {
            next_post_out[static_cast<int64_t>(global_row) * 4 + k] = post;
        }
        next_comb_out[static_cast<int64_t>(global_row) * 16 + j * 4 + k] = c;
    }
    return pre;
}

// ============================================================================
// KERNEL 1: TP8 MNNVL Fused 1-Shot AR + Single-Pass mHC Boundary
// ============================================================================

struct OneshotTp8ArMhcParams {
    const __nv_bfloat16* x_local;      // [M, 4096] local partial (kDeferredMode == 0)
    const __nv_bfloat16* moe_routed;   // [num_permuted, 4096] BF16 (kDeferredMode == 1)
    const void* moe_weights;           // [M, top_k] BF16 or FP32
    const int32_t* moe_perm_idx;       // [M, top_k] int32 (<0 skipped)
    float* moe_fp32;                   // [M, 4096] FP32 atomic buffer (kDeferredMode == 2, zeroed in-place!)
    const __nv_bfloat16* moe_shared;   // [M, 4096] BF16 or nullptr
    int moe_top_k;
    int moe_weights_fp32;
    int moe_weights_row_stride;
    int moe_perm_row_stride;

    const __nv_bfloat16* residual;     // [M, 4, 4096]
    const float* prev_post;            // [M, 4]
    const float* prev_comb;            // [M, 4, 4]
    const float* hc_fn;                // [24, 16384]
    const float* hc_scale;             // [3]
    const float* hc_base;              // [24]
    const __nv_bfloat16* norm_weight;  // [4096]
    __nv_bfloat16* residual_out;       // [M, 4, 4096]
    __nv_bfloat16* x_normed;           // [M, 4096]
    float* next_post;                  // [M, 4]
    float* next_comb;                  // [M, 4, 4]
    float* part_ws;                    // [M * S_K * 32]
    uint32_t* tickets;                 // [M]

    // 8-Rank MNNVL Symmetric Buffers:
    //   Sentinel ring (kMode 0, 1): [4 slots, 8 lanes, MAX_M, 512] uint4
    //   Multimem (kMode 2):         [4 slots, MAX_M, 512] uint4 + flags [4 slots, MAX_M] u32
    uint4* my_sentinel_buf;
    uint4* mc_sentinel_buf;                // multicast VA of sentinel buffer (kMode 0)
    uint4* peer_sentinel_buf[8];           // unicast VAs of all 8 ranks (kMode 1)
    uint4* my_mm_buf;                  // local VA of Multimem data buffer (kMode 2)
    uint4* mc_mm_buf;                  // multicast VA of Multimem data buffer (kMode 2)
    uint32_t* my_mm_flags;             // local VA of Multimem flag buffer [4 * MAX_M]
    uint32_t* mc_mm_flags;             // multicast VA of Multimem flag buffer [4 * MAX_M]
    uint32_t* row_steps;               // [MAX_M] monotonic per-row step counter
    int64_t lane_stride_u4;            // MAX_M * 512
    int64_t slot_stride_u4;            // 8 * MAX_M * 512
    int rank;
    int max_m;
    int M;
    unsigned long long deadline_ns;
    float rms_eps;
    float hc_eps;
    float norm_eps;
    float hc_post_mult;
};

template <int kMode, int kSplitsK, int kSinkhornIters = 20, bool kUsePDL = true, int kDeferredMode = 0>
__global__ __launch_bounds__(128) void oneshot_tp8_ar_mhc_kernel(
    const __grid_constant__ OneshotTp8ArMhcParams p) {
    static_assert(kMode >= 0 && kMode <= 2);
    static_assert(kHidden % kSplitsK == 0 && (kHidden / kSplitsK) % 128 == 0);
    constexpr int kHSlice = kHidden / kSplitsK;     // 128, 256, 512, or 1024
    constexpr int kArThr = kHSlice / 8;             // 16, 32, 64, or 128 uint4 threads
    constexpr int kDotIters = kHSlice / 128;        // 1, 2, 4, or 8

    const int tid = threadIdx.x;   // 0..127
    const int warp = tid >> 5;     // 0..3
    const int lane = tid & 31;     // 0..31
    const int s = blockIdx.x;      // 0..kSplitsK-1
    const int t = blockIdx.y;      // 0..M-1
    const int h_base = s * kHSlice;

    __shared__ __align__(128) __nv_bfloat16 smem_r[4][kHSlice];
    __shared__ float smem_sq[4];
    __shared__ float smem_mix[32];
    __shared__ float smem_pre[4];
    __shared__ int is_last_cta;

    // 4 warps -> 6 channels/warp
    const float* fn[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        fn[c] = p.hc_fn + static_cast<int64_t>(warp + c * 4) * kDimK;
    }

    // Prefetch st=0, it=0 hc_fn weights BEFORE PDL wait!
    float4 w_cur[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        w_cur[c] = ld_global_nc_f4(fn[c] + h_base + lane * 4);
    }

    if constexpr (kUsePDL) {
        pdl_wait();
    }

    // Monotonic per-row step counter (acquire-read after PDL wait, release-updated by winning CTA)
    const uint32_t step = ld_acquire_gpu_u32(p.row_steps + t);
    const uint32_t slot = step & 3u;
    const uint32_t clear_slot = (step + 2u) & 3u;

    // Phase 0 + 1a: 8-Rank MNNVL AR + exact hc_post (overlapped with R_in loads!)
    float sq_local = 0.0f;

    if constexpr (kMode == kModeMultimemLdReduce) {
        // ---- MODE 2: Hardware NVSwitch SHARP multimem.ld_reduce ----
        const int h_off = h_base + tid * 8;
        const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);
        const int64_t mm_off = static_cast<int64_t>(slot) * p.lane_stride_u4 + vec_off;

        if (tid < kArThr) {
            uint4 local_u4;
            if constexpr (kDeferredMode == 2) {
                local_u4 = compute_deferred_fp32_u4(p.moe_fp32, p.moe_shared, t, h_off, vec_off);
            } else if constexpr (kDeferredMode == 1) {
                local_u4 = compute_deferred_moe_u4(
                    p.moe_routed, p.moe_weights, p.moe_perm_idx, p.moe_shared,
                    p.moe_top_k, p.moe_weights_fp32, p.moe_weights_row_stride, p.moe_perm_row_stride,
                    t, h_off >> 3, vec_off);
            } else {
                local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
            }
            st_sys_u4(p.my_mm_buf + mm_off, local_u4);
        }
        __threadfence_system();
        __syncthreads();

        // CTA thread 0 releases local writes via multicast flag increment
        if (tid == 0) {
            if (s == 0) {
                st_sys_u32(p.my_mm_flags + static_cast<int64_t>(clear_slot) * p.max_m + t, 0u);
            }
            multimem_red_release_add_u32(p.mc_mm_flags + static_cast<int64_t>(slot) * p.max_m + t, 1u);
        }

        // OVERLAPPED WITH NVSWITCH BARRIER FLIGHT: load prev_post, prev_comb, 4-stream R_in[0..3]!
        float post[4], comb[16];
        uint4 rv[4];
        if (tid < kArThr) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);
            const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);
            }
        }

        if (tid == 0) {
            const uint32_t target = static_cast<uint32_t>(kWorld * kSplitsK);
            const uint32_t* fptr = p.my_mm_flags + static_cast<int64_t>(slot) * p.max_m + t;
            PollDeadline dl;
            while (ld_acquire_sys_u32(fptr) < target) {
                if (dl.expired(p.deadline_ns)) __trap();
            }
        }
        __syncthreads();

        if (tid < kArThr) {
            // Single hardware NVSwitch FP32-accumulated BF16x8 reduction!
            const uint4 xv = multimem_ld_reduce_bf16_u4(p.mc_mm_buf + mm_off);
            const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
            const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
            const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
            const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

            __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 out_u;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 xx = __bfloat1622float2(xp[k]);
                    const float2 r0 = __bfloat1622float2(rp0[k]);
                    const float2 r1 = __bfloat1622float2(rp1[k]);
                    const float2 r2 = __bfloat1622float2(rp2[k]);
                    const float2 r3 = __bfloat1622float2(rp3[k]);

                    float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
                    float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
                    ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
                    ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
                    ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
                    ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
                    ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
                    ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

                    op[k] = __floats2bfloat162_rn(ax, ay);
                    const float2 rf = __bfloat1622float2(op[k]);
                    sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
                    sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
                }
                *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
                *reinterpret_cast<uint4*>(&smem_r[c][tid * 8]) = out_u;
            }
        }
    } else {
        // ---- MODE 0 (MCAST_1SHOT) & MODE 1 (UNICAST_1SHOT): 1-Shot Sentinel ----
        if (tid < kArThr) {
            const int h_off = h_base + tid * 8;
            const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);

            // 1. Load local partial (or deferred MoE finalize + shared) and IMMEDIATELY publish!
            uint4 local_u4;
            if constexpr (kDeferredMode == 2) {
                local_u4 = compute_deferred_fp32_u4(p.moe_fp32, p.moe_shared, t, h_off, vec_off);
            } else if constexpr (kDeferredMode == 1) {
                local_u4 = compute_deferred_moe_u4(
                    p.moe_routed, p.moe_weights, p.moe_perm_idx, p.moe_shared,
                    p.moe_top_k, p.moe_weights_fp32, p.moe_weights_row_stride, p.moe_perm_row_stride,
                    t, h_off >> 3, vec_off);
            } else {
                local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
            }
            const uint4 send_u4 = canon_u4(local_u4);
            const int64_t slot_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            const int64_t my_lane_off = slot_off + static_cast<int64_t>(p.rank) * p.lane_stride_u4;

            if constexpr (kMode == kModeMcast1Shot) {
                // Single NVSwitch hardware multicast store to all 8 ranks!
                multimem_st_sys_u4(p.mc_sentinel_buf + my_lane_off, send_u4);
            } else {
                // Cyclic staggered unicast stores to the 7 remote peers
                #pragma unroll
                for (int d = 1; d < kWorld; ++d) {
                    const int peer = (p.rank + d) & 7;
                    st_sys_u4(p.peer_sentinel_buf[peer] + my_lane_off, send_u4);
                }
            }

            // 2. OVERLAPPED WITH MNNVL FLIGHT (~2.0-2.5 us):
            //    (a) Re-arm quiescent slot (step + 2) & 3 in local buffer
            const uint4 sent_u4 = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
            const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
            #pragma unroll
            for (int r = 0; r < kWorld; ++r) {
                if constexpr (kMode == kModeUnicast1Shot) {
                    if (r == p.rank) continue;
                }
                st_sys_u4(p.my_sentinel_buf + clr_base + static_cast<int64_t>(r) * p.lane_stride_u4, sent_u4);
            }

            //    (b) Load prev_post, prev_comb, and 4-stream R_in[0..3] while packets fly!
            float post[4], comb[16];
            #pragma unroll
            for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);

            const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
            uint4 rv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);
            }

            // 3. Poll all 7 remote peer lanes and accumulate in DETERMINISTIC rank order 0..7!
            //    (Exact rank-order FP32 summation ensures 100% bit-identical cross-rank parity!)
            float acc_x[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int r = 0; r < kWorld; ++r) {
                uint4 rp;
                if (r == p.rank) {
                    rp = local_u4;
                } else {
                    const uint4* poll_ptr = p.my_sentinel_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4;
                    rp = ld_sys_u4(poll_ptr);
                    PollDeadline dl;
                    while (has_sentinel_u4(rp)) {
                        if (dl.expired(p.deadline_ns)) __trap();
                        rp = ld_sys_u4(poll_ptr);
                    }
                }
                acc_u4_fp32(acc_x, rp);
            }

            // Round reduced x to BF16 (matches standalone custom BF16 all-reduce semantics)
            const uint4 xv = pack_fp32_to_u4(acc_x);
            const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
            const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
            const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
            const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

            // 4. Exact FP32 hc_post + R_new global & SMEM store + sum_sq
            __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 out_u;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 xx = __bfloat1622float2(xp[k]);
                    const float2 r0 = __bfloat1622float2(rp0[k]);
                    const float2 r1 = __bfloat1622float2(rp1[k]);
                    const float2 r2 = __bfloat1622float2(rp2[k]);
                    const float2 r3 = __bfloat1622float2(rp3[k]);

                    float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
                    float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
                    ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
                    ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
                    ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
                    ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
                    ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
                    ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

                    op[k] = __floats2bfloat162_rn(ax, ay);
                    const float2 rf = __bfloat1622float2(op[k]);
                    sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
                    sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
                }
                *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
                *reinterpret_cast<uint4*>(&smem_r[c][tid * 8]) = out_u;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_local = __fadd_rn(sq_local, __shfl_xor_sync(0xffffffffu, sq_local, off));
    }
    if (lane == 0) smem_sq[warp] = sq_local;
    __syncthreads();

    // Phase 1b: Software-pipelined exact FP32 hc_fn dot (6 channels/warp!)
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kTotalSteps = 4 * kDotIters;
    #pragma unroll
    for (int step_it = 0; step_it < kTotalSteps; ++step_it) {
        const int st = step_it / kDotIters;
        const int it = step_it - st * kDotIters;
        const int h_loc = it * 128 + lane * 4;
        const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[st][h_loc]);

        float4 w_nxt[6];
        if (step_it + 1 < kTotalSteps) {
            const int n_st = (step_it + 1) / kDotIters;
            const int n_it = (step_it + 1) - n_st * kDotIters;
            const int n_off = n_st * kHidden + h_base + n_it * 128 + lane * 4;
            #pragma unroll
            for (int c = 0; c < 6; ++c) w_nxt[c] = ld_global_nc_f4(fn[c] + n_off);
        }

        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
        const float2 f0 = __bfloat1622float2(rp[0]);
        const float2 f1 = __bfloat1622float2(rp[1]);
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            acc[c] = __fmaf_rn(w_cur[c].x, f0.x,
                     __fmaf_rn(w_cur[c].y, f0.y,
                     __fmaf_rn(w_cur[c].z, f1.x,
                     __fmaf_rn(w_cur[c].w, f1.y, acc[c]))));
        }

        if (step_it + 1 < kTotalSteps) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) w_cur[c] = w_nxt[c];
        }
    }

    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xffffffffu, acc[c], off));
        }
    }

    float* my_part = p.part_ws + (static_cast<int64_t>(t) * kSplitsK + s) * kPartStride;
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) my_part[warp + c * 4] = acc[c];
        if (warp == 0) {
            my_part[24] = __fadd_rn(__fadd_rn(smem_sq[0], smem_sq[1]), __fadd_rn(smem_sq[2], smem_sq[3]));
        }
    }

    __syncthreads();
    if (tid == 0) {
        is_last_cta = (atomic_add_acq_rel_gpu(p.tickets + t, 1u) == static_cast<uint32_t>(kSplitsK - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last_cta) {
        return;
    }

    // Phase 2: 128 threads -> 4 uint4/thread (all 512 uint4s = 4096 BF16)
    const __nv_bfloat16* r_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
    uint4 r0[4], r1[4], r2[4], r3[4], nw[4];

    if (warp != 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            r0[j] = ld_global_cg_u4(r_row + 0 * kHidden + vid * 8);
            r1[j] = ld_global_cg_u4(r_row + 1 * kHidden + vid * 8);
            r2[j] = ld_global_cg_u4(r_row + 2 * kHidden + vid * 8);
            r3[j] = ld_global_cg_u4(r_row + 3 * kHidden + vid * 8);
            nw[j] = *reinterpret_cast<const uint4*>(p.norm_weight + vid * 8);
        }
    } else {
        const int ch = (lane < kChannels) ? lane : 0;
        const float* base_p = p.part_ws + static_cast<int64_t>(t) * kSplitsK * kPartStride + ch;
        float sum_v = 0.0f;
        if constexpr (kSplitsK <= 16) {
            float v[kSplitsK];
            #pragma unroll
            for (int sp = 0; sp < kSplitsK; ++sp) v[sp] = ld_global_cg_f1(base_p + sp * kPartStride);
            #pragma unroll
            for (int sp = 0; sp < kSplitsK; ++sp) sum_v = __fadd_rn(sum_v, v[sp]);
        } else {
            #pragma unroll
            for (int sp0 = 0; sp0 < kSplitsK; sp0 += 16) {
                float v[16];
                #pragma unroll
                for (int u = 0; u < 16; ++u) v[u] = ld_global_cg_f1(base_p + (sp0 + u) * kPartStride);
                #pragma unroll
                for (int u = 0; u < 16; ++u) sum_v = __fadd_rn(sum_v, v[u]);
            }
        }
        smem_mix[lane] = sum_v;
        __syncwarp();

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            r0[j] = ld_global_cg_u4(r_row + 0 * kHidden + vid * 8);
            r1[j] = ld_global_cg_u4(r_row + 1 * kHidden + vid * 8);
            r2[j] = ld_global_cg_u4(r_row + 2 * kHidden + vid * 8);
            r3[j] = ld_global_cg_u4(r_row + 3 * kHidden + vid * 8);
            nw[j] = *reinterpret_cast<const uint4*>(p.norm_weight + vid * 8);
        }

        const float pre = sinkhorn_16lane_core<kSinkhornIters>(
            lane & 15, smem_mix, p.hc_scale, p.hc_base,
            t, (lane < 16), p.next_post, p.next_comb,
            p.rms_eps, p.hc_eps, p.hc_post_mult);
        if (lane < 4) smem_pre[lane] = pre;
    }
    __syncthreads();

    const float p0 = smem_pre[0], p1 = smem_pre[1], p2 = smem_pre[2], p3 = smem_pre[3];
    float val[4][8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[j]);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[j]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[j]);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[j]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(b0[k]);
            const float2 f1 = __bfloat1622float2(b1[k]);
            const float2 f2 = __bfloat1622float2(b2[k]);
            const float2 f3 = __bfloat1622float2(b3[k]);

            float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
            float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
            const float2 cr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
            val[j][2 * k]     = cr.x;
            val[j][2 * k + 1] = cr.y;
            sum_sq = __fmaf_rn(cr.x, cr.x, sum_sq);
            sum_sq = __fmaf_rn(cr.y, cr.y, sum_sq);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
    }
    if (lane == 0) smem_sq[warp] = sum_sq;
    __syncthreads();

    float total = __fadd_rn(__fadd_rn(smem_sq[0], smem_sq[1]), __fadd_rn(smem_sq[2], smem_sq[3]));
    float mean, inv_rms;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
    asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

    __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int vid = tid + j * 128;
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[j]);
        uint4 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 wf = __bfloat1622float2(wp[k]);
            op[k] = __floats2bfloat162_rn(
                __fmul_rn(__fmul_rn(val[j][2 * k],     inv_rms), wf.x),
                __fmul_rn(__fmul_rn(val[j][2 * k + 1], inv_rms), wf.y));
        }
        *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
    }

    __syncthreads();
    if (tid == 0) {
        st_release_gpu_u32(p.tickets + t, 0u);
        st_release_gpu_u32(p.row_steps + t, step + 1u);
    }
    if constexpr (kUsePDL) {
        pdl_trigger();
    }
}

// ============================================================================
// KERNEL 2: 8-Rank MNNVL Fused AR + (Optional Residual) + RMSNorm(4096)
// For Draft L45 (Row-Parallel eh_proj, o_proj, BF16 MoE MLP boundaries)!
// Grid = (M,), 256 threads = 8 warps, 2 uint4s (16 BF16) per thread = 4096.
// ============================================================================

struct ArRmsNormTp8Params {
    const __nv_bfloat16* x_local;      // [M, 4096]
    const __nv_bfloat16* residual_in;  // [M, 4096] or nullptr
    const __nv_bfloat16* norm_weight;  // [4096]
    __nv_bfloat16* x_normed;           // [M, 4096]
    __nv_bfloat16* residual_out;       // [M, 4096] or nullptr
    uint4* my_sentinel_buf;
    uint4* mc_sentinel_buf;
    uint4* peer_sentinel_buf[8];
    uint4* my_mm_buf;
    uint4* mc_mm_buf;
    uint32_t* my_mm_flags;
    uint32_t* mc_mm_flags;
    uint32_t* row_steps;               // [MAX_M]
    int64_t lane_stride_u4;
    int64_t slot_stride_u4;
    int rank;
    int max_m;
    unsigned long long deadline_ns;
    float norm_eps;
};

template <int kMode, bool kHasResidual, bool kUsePDL = true>
__global__ __launch_bounds__(256) void oneshot_tp8_ar_rmsnorm_kernel(
    const __grid_constant__ ArRmsNormTp8Params p) {
    static_assert(kMode >= 0 && kMode <= 2);
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int t = blockIdx.x;      // 0..M-1

    __shared__ float smem_sq[8];

    // Prefetch norm_weight BEFORE PDL wait!
    uint4 nw0 = reinterpret_cast<const uint4*>(p.norm_weight)[tid];
    uint4 nw1 = reinterpret_cast<const uint4*>(p.norm_weight)[tid + 256];

    if constexpr (kUsePDL) {
        pdl_wait();
    }

    const uint32_t step = ld_acquire_gpu_u32(p.row_steps + t);
    const uint32_t slot = step & 3u;
    const uint32_t clear_slot = (step + 2u) & 3u;

    const int64_t row_base = static_cast<int64_t>(t) * kRowVecs;
    const int64_t v0 = row_base + tid;
    const int64_t v1 = row_base + tid + 256;

    uint4 red0, red1;
    uint4 res0, res1;

    if constexpr (kMode == kModeMultimemLdReduce) {
        const int64_t mm_base = static_cast<int64_t>(slot) * p.lane_stride_u4;
        const uint4 loc0 = reinterpret_cast<const uint4*>(p.x_local)[v0];
        const uint4 loc1 = reinterpret_cast<const uint4*>(p.x_local)[v1];
        st_sys_u4(p.my_mm_buf + mm_base + v0, loc0);
        st_sys_u4(p.my_mm_buf + mm_base + v1, loc1);
        __threadfence_system();
        __syncthreads();

        if (tid == 0) {
            st_sys_u32(p.my_mm_flags + static_cast<int64_t>(clear_slot) * p.max_m + t, 0u);
            multimem_red_release_add_u32(p.mc_mm_flags + static_cast<int64_t>(slot) * p.max_m + t, 1u);
        }
        if constexpr (kHasResidual) {
            res0 = reinterpret_cast<const uint4*>(p.residual_in)[v0];
            res1 = reinterpret_cast<const uint4*>(p.residual_in)[v1];
        }
        if (tid == 0) {
            const uint32_t* fptr = p.my_mm_flags + static_cast<int64_t>(slot) * p.max_m + t;
            PollDeadline dl;
            while (ld_acquire_sys_u32(fptr) < static_cast<uint32_t>(kWorld)) {
                if (dl.expired(p.deadline_ns)) __trap();
            }
        }
        __syncthreads();
        red0 = multimem_ld_reduce_bf16_u4(p.mc_mm_buf + mm_base + v0);
        red1 = multimem_ld_reduce_bf16_u4(p.mc_mm_buf + mm_base + v1);
    } else {
        const uint4 loc0 = reinterpret_cast<const uint4*>(p.x_local)[v0];
        const uint4 loc1 = reinterpret_cast<const uint4*>(p.x_local)[v1];
        const uint4 s0 = canon_u4(loc0);
        const uint4 s1 = canon_u4(loc1);

        const int64_t s_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        const int64_t my_lane = static_cast<int64_t>(p.rank) * p.lane_stride_u4;
        if constexpr (kMode == kModeMcast1Shot) {
            multimem_st_sys_u4(p.mc_sentinel_buf + s_off + my_lane + v0, s0);
            multimem_st_sys_u4(p.mc_sentinel_buf + s_off + my_lane + v1, s1);
        } else {
            #pragma unroll
            for (int d = 1; d < kWorld; ++d) {
                const int peer = (p.rank + d) & 7;
                st_sys_u4(p.peer_sentinel_buf[peer] + s_off + my_lane + v0, s0);
                st_sys_u4(p.peer_sentinel_buf[peer] + s_off + my_lane + v1, s1);
            }
        }

        // Overlapped with MNNVL flight: clear quiescent slot + load residual
        const uint4 sent = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
        const int64_t c_off = static_cast<int64_t>(clear_slot) * p.slot_stride_u4;
        #pragma unroll
        for (int r = 0; r < kWorld; ++r) {
            if constexpr (kMode == kModeUnicast1Shot) {
                if (r == p.rank) continue;
            }
            const int64_t rl = static_cast<int64_t>(r) * p.lane_stride_u4;
            st_sys_u4(p.my_sentinel_buf + c_off + rl + v0, sent);
            st_sys_u4(p.my_sentinel_buf + c_off + rl + v1, sent);
        }

        if constexpr (kHasResidual) {
            res0 = reinterpret_cast<const uint4*>(p.residual_in)[v0];
            res1 = reinterpret_cast<const uint4*>(p.residual_in)[v1];
        }

        float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int r = 0; r < kWorld; ++r) {
            uint4 p0, p1;
            if (r == p.rank) {
                p0 = loc0;
                p1 = loc1;
            } else {
                const int64_t rl = static_cast<int64_t>(r) * p.lane_stride_u4;
                const uint4* ptr0 = p.my_sentinel_buf + s_off + rl + v0;
                p0 = ld_sys_u4(ptr0);
                PollDeadline dl0;
                while (has_sentinel_u4(p0)) {
                    if (dl0.expired(p.deadline_ns)) __trap();
                    p0 = ld_sys_u4(ptr0);
                }
                const uint4* ptr1 = p.my_sentinel_buf + s_off + rl + v1;
                p1 = ld_sys_u4(ptr1);
                PollDeadline dl1;
                while (has_sentinel_u4(p1)) {
                    if (dl1.expired(p.deadline_ns)) __trap();
                    p1 = ld_sys_u4(ptr1);
                }
            }
            acc_u4_fp32(a0, p0);
            acc_u4_fp32(a1, p1);
        }
        red0 = pack_fp32_to_u4(a0);
        red1 = pack_fp32_to_u4(a1);
    }

    float a0[8], a1[8];
    if constexpr (kHasResidual) {
        const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&red0);
        const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&red1);
        const __nv_bfloat162* r0p = reinterpret_cast<const __nv_bfloat162*>(&res0);
        const __nv_bfloat162* r1p = reinterpret_cast<const __nv_bfloat162*>(&res1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x0p[i]);
            float2 fr0 = __bfloat1622float2(r0p[i]);
            a0[2 * i] = fx0.x + fr0.x; a0[2 * i + 1] = fx0.y + fr0.y;
            float2 fx1 = __bfloat1622float2(x1p[i]);
            float2 fr1 = __bfloat1622float2(r1p[i]);
            a1[2 * i] = fx1.x + fr1.x; a1[2 * i + 1] = fx1.y + fr1.y;
        }
        red0 = pack_fp32_to_u4(a0);
        red1 = pack_fp32_to_u4(a1);
        reinterpret_cast<uint4*>(p.residual_out)[v0] = red0;
        reinterpret_cast<uint4*>(p.residual_out)[v1] = red1;
    }

    float sq = 0.0f;
    const __nv_bfloat162* c0 = reinterpret_cast<const __nv_bfloat162*>(&red0);
    const __nv_bfloat162* c1 = reinterpret_cast<const __nv_bfloat162*>(&red1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(c0[i]);
        float2 f1 = __bfloat1622float2(c1[i]);
        a0[2 * i] = f0.x; a0[2 * i + 1] = f0.y;
        a1[2 * i] = f1.x; a1[2 * i + 1] = f1.y;
        sq = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, sq));
        sq = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, sq));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
    if (lane == 0) smem_sq[warp] = sq;
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total = __fadd_rn(total, smem_sq[w]);
    float mean, inv_rms;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
    asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

    const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
    const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
    uint4 out0, out1;
    __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(w0[i]);
        float2 fw1 = __bfloat1622float2(w1[i]);
        o0[i] = __floats2bfloat162_rn(a0[2 * i] * inv_rms * fw0.x, a0[2 * i + 1] * inv_rms * fw0.y);
        o1[i] = __floats2bfloat162_rn(a1[2 * i] * inv_rms * fw1.x, a1[2 * i + 1] * inv_rms * fw1.y);
    }
    reinterpret_cast<uint4*>(p.x_normed)[v0] = out0;
    reinterpret_cast<uint4*>(p.x_normed)[v1] = out1;

    __syncthreads();
    if (tid == 0) {
        st_release_gpu_u32(p.row_steps + t, step + 1u);
    }
    if constexpr (kUsePDL) {
        pdl_trigger();
    }
}

// ============================================================================
// Launch helpers (with optional PDL via cudaLaunchKernelEx)
// ============================================================================

template <int kMode, int kSplitsK, bool kUsePDL, int kDeferredMode>
inline cudaError_t launch_tp8_oneshot_impl(const OneshotTp8ArMhcParams& p, cudaStream_t stream) {
    dim3 grid(kSplitsK, p.M, 1);
    dim3 block(128, 1, 1);
    if constexpr (kUsePDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, oneshot_tp8_ar_mhc_kernel<kMode, kSplitsK, 20, true, kDeferredMode>, p);
    } else {
        oneshot_tp8_ar_mhc_kernel<kMode, kSplitsK, 20, false, kDeferredMode><<<grid, block, 0, stream>>>(p);
        return cudaGetLastError();
    }
}

inline cudaError_t launch_oneshot_tp8_ar_mhc(
    const OneshotTp8ArMhcParams& p, int mode, int splits_k, bool use_pdl, int deferred_mode, cudaStream_t stream) {
#define DISPATCH_TP8_ONESHOT(MD, SK) \
    if (mode == MD && splits_k == SK) { \
        if (deferred_mode == 2) \
            return use_pdl ? launch_tp8_oneshot_impl<MD, SK, true, 2>(p, stream) : launch_tp8_oneshot_impl<MD, SK, false, 2>(p, stream); \
        else if (deferred_mode == 1) \
            return use_pdl ? launch_tp8_oneshot_impl<MD, SK, true, 1>(p, stream) : launch_tp8_oneshot_impl<MD, SK, false, 1>(p, stream); \
        else \
            return use_pdl ? launch_tp8_oneshot_impl<MD, SK, true, 0>(p, stream) : launch_tp8_oneshot_impl<MD, SK, false, 0>(p, stream); \
    }
    DISPATCH_TP8_ONESHOT(0, 4)
    DISPATCH_TP8_ONESHOT(0, 8)
    DISPATCH_TP8_ONESHOT(0, 16)
    DISPATCH_TP8_ONESHOT(0, 32)
    DISPATCH_TP8_ONESHOT(1, 4)
    DISPATCH_TP8_ONESHOT(1, 8)
    DISPATCH_TP8_ONESHOT(1, 16)
    DISPATCH_TP8_ONESHOT(1, 32)
#undef DISPATCH_TP8_ONESHOT
    return cudaErrorInvalidValue;
}

template <int kMode, bool kHasResidual, bool kUsePDL>
inline cudaError_t launch_tp8_arn_impl(const ArRmsNormTp8Params& p, int M, cudaStream_t stream) {
    dim3 grid(M, 1, 1);
    dim3 block(256, 1, 1);
    if constexpr (kUsePDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, oneshot_tp8_ar_rmsnorm_kernel<kMode, kHasResidual, true>, p);
    } else {
        oneshot_tp8_ar_rmsnorm_kernel<kMode, kHasResidual, false><<<grid, block, 0, stream>>>(p);
        return cudaGetLastError();
    }
}

inline cudaError_t launch_ar_rmsnorm_tp8(
    const ArRmsNormTp8Params& p, int M, int mode, bool has_residual, bool use_pdl, cudaStream_t stream) {
#define DISPATCH_TP8_ARN(MD, RES) \
    if (mode == MD && has_residual == RES) \
        return use_pdl ? launch_tp8_arn_impl<MD, RES, true>(p, M, stream) : launch_tp8_arn_impl<MD, RES, false>(p, M, stream);
    DISPATCH_TP8_ARN(0, false)
    DISPATCH_TP8_ARN(0, true)
    DISPATCH_TP8_ARN(1, false)
    DISPATCH_TP8_ARN(1, true)
    DISPATCH_TP8_ARN(2, false)
    DISPATCH_TP8_ARN(2, true)
#undef DISPATCH_TP8_ARN
    return cudaErrorInvalidValue;
}

}  // namespace oneshot_mnnvl_tp8
