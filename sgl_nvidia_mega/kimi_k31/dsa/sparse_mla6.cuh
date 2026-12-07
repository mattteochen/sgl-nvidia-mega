// SPDX-License-Identifier: Apache-2.0
// K3.1 sparse MLA core at the real per-rank head count (1-8 heads, 6 at TP16; no padding to 16): split-KV partials
// for the fold in MlaValueFold (kimi_k31/sm103/k3/mla/value.py). Ported from NV #192 (sgl-nvidia-mega
// kimi_k31/dsa/sparse_mla6.cuh, NV tree c5deb884b1) without its tagged (request-sharded) mode. Replaces trtllm-gen's
// sparse MLA decode (heads padded to 16, its own split reduction) on the DCP1 sparse verify path (dsa/verify.py).
//
// Per query row r (one verify token) and split c (tokens [c*T, c*T + T) of the row's 2048 selected slots):
//   s[h, j] = (q[r, h, :576] . kv[slot_j, :576]) * scale_log2       FP8 x FP8 -> FP32 (mma.sync e4m3, FP32 acc)
//   valid j: j < min(len[r], 2048) and slot_j >= 0                   (else s = -inf, the KV row is zeroed)
//   m[h]    = max_j s[h, j]                                           (-inf when the split has no valid token)
//   p[h, j] = ex2.approx(s[h, j] - m[h])                              (m[h] = -inf -> 0 is used)
//   l[h]    = sum_j p[h, j]                                           (FP32)
//   U[h, :] = sum_j f16(p[h, j]) * kv[slot_j, :512]                   (FP8 -> FP16 exact, mma.sync f16, FP32 acc)
// Written: partial[r, c, h, :512] = U (unnormalized FP32), stats[r, c, h] = (m, l). The fold computes
//   M = max_c m_c, w_c = ex2(m_c - M), latent = (sum_c w_c U_c) / (sum_c w_c l_c) * bmm2_scale  -> BF16.
// Not bitwise equal to trtllm-gen: P stays FP16 here (trtllm-gen quantizes P to E4M3 for the P.V bmm), the partials
// are unnormalized FP32 (trtllm-gen: BF16 partials and its own split reduction), and the summation orders differ.
// scale_log2 = bmm1_scale * log2(e) as stock's mScaleSoftmaxLog2.
//
// Grid (ceil(2048 / T) splits, rows), 32 * W threads. Warp w gathers and scores tokens [w*T/W, (w+1)*T/W) of the
// split; for P.V warp w < 4 owns latent dims [128w, 128w + 128) over all T tokens. Heads are the n = 8 side of one
// mma.m16n8k32 (B operand), so a CTA serves at most 8 heads; heads H..7 are zero rows in SMEM. Synchronization: PDL
// only (griddepcontrol.wait before the first read of any predecessor output; launch_dependents at entry, no memory
// effect needed because the dependent waits for this grid's completion); KV rows arrive by cp.async (generic proxy) +
// wait_group + bar.sync.
#include <cuda_fp16.h>
#include <cstdint>

namespace k31_sparse_mla6 {

constexpr int kTopK = 2048, kDim = 576, kLatent = 512;
constexpr int kPitch = kDim + 16;  // SMEM row bytes: 8 consecutive rows hit 8 distinct 16-byte bank groups

struct Params {
  const uint8_t* q;         // [rows, H, 576] FP8 E4M3 (row stride q_stride bytes)
  const uint8_t* kv;        // [slots, 576] FP8 E4M3 (the page-64 pool viewed flat)
  const int32_t* selected;  // [rows, 2048] physical slots, -1 = none (row stride sel_stride)
  const int32_t* lengths;   // [rows] causal lengths
  float* partial;           // [rows, C, H, 512]
  float2* stats;            // [rows, C, H] (m, l)
  int64_t q_stride, sel_stride;
  int64_t num_slots;  // slots in the pool: a slot outside [0, num_slots) is treated as no slot
  float scale_log2;
};

template <int T, int W>
struct Smem {
  static constexpr int kPPitch = T * 2 + 16;  // FP16 P row bytes (conflict-free 32-bit fragment loads)
  uint8_t kv[T][kPitch];
  uint8_t q[8][kPitch];  // heads H..7 zero
  uint8_t p[8][kPPitch];
  int32_t slot[T];
  float max[W][8];
  float sum[W][8];
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// Wait until at most n of this thread's commit groups are pending (n is a constant after unrolling).
__device__ __forceinline__ void cp_async_wait_pending(int n) {
  if (n <= 0) cp_async_wait<0>();
  else if (n == 1) cp_async_wait<1>();
  else if (n == 2) cp_async_wait<2>();
  else cp_async_wait<3>();
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ int ld_coherent(const int32_t* p) {
  int v;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p))
               : "memory");
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p))
               : "memory");
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// One ldmatrix.trans b16 word of FP8 V = bytes (V[k][d], V[k][d+1], V[k+1][d], V[k+1][d+1]) -> the FP16 A words of
// latent dims d and d+1 at tokens (k, k+1): lo = (V[k][d], V[k+1][d]), hi = (V[k][d+1], V[k+1][d+1]). Exact.
__device__ __forceinline__ void fp8_pairs_to_f16(uint32_t word, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b32 t; .reg .b16 a, b;\n"
      "prmt.b32 t, %2, 0, 0x3120;\n"
      "mov.b32 {a, b}, t;\n"
      "cvt.rn.f16x2.e4m3x2 %0, a;\n"
      "cvt.rn.f16x2.e4m3x2 %1, b;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(word));
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// W warps gather and score T / W tokens each (a multiple of 16); warps 0-3 run P.V (128 latent dims each).
template <int H, int T, int W>
__global__ void __launch_bounds__(32 * W) sparse_mla6_kernel(const __grid_constant__ Params p) {
  static_assert(H >= 1 && H <= 8 && W >= 4 && T % (16 * W) == 0, "heads <= 8; >= 4 warps; 16-token m-tiles per warp");
  constexpr int kThreads = 32 * W, kSplits = (kTopK + T - 1) / T, kTw = T / W, kMt = kTw / 16;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Smem<T, W>& s = *reinterpret_cast<Smem<T, W>*>(smem_raw);
  const int split = blockIdx.x, row = blockIdx.y;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;

  pdl_trigger();  // MlaValueFold launches and stages W_UV; it waits for this grid before reading its outputs
  for (int i = tid; i < (8 - H) * kPitch / 16; i += kThreads) {  // pad heads: no predecessor data
    reinterpret_cast<uint4*>(s.q[H])[i] = make_uint4(0, 0, 0, 0);
  }
  pdl_wait();  // every read below is of predecessor output (top-k slots, MLA query, KV rows, lengths)

  const int len = min(ld_coherent(p.lengths + row), kTopK);
  const int32_t* sel = p.selected + row * p.sel_stride + split * T;
  for (int j = tid; j < T; j += kThreads) {
    const int slot = split * T + j < kTopK ? ld_coherent(sel + j) : -1;  // the last split may end past 2048
    s.slot[j] = (split * T + j < len && slot >= 0 && slot < p.num_slots) ? slot : -1;
  }
  // Query (group 0 with the first m-tile of every warp's tokens).
  const uint8_t* q = p.q + row * p.q_stride;
  for (int c = tid; c < H * (kDim / 16); c += kThreads) {
    cp_async16(&s.q[c / (kDim / 16)][(c % (kDim / 16)) * 16], q + c * 16);
  }
  __syncthreads();  // slots visible to every warp
  // KV rows of this warp's tokens, one commit group per m-tile (16 rows x 36 chunks; lanes walk the chunks).
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int r0 = warp * kTw + mt * 16;
#pragma unroll
    for (int i = 0; i < 16 * (kDim / 16) / 32; ++i) {
      const int c = lane + 32 * i, r = r0 + c / (kDim / 16), col = (c % (kDim / 16)) * 16;
      const int slot = s.slot[r];
      if (slot >= 0) {
        cp_async16(&s.kv[r][col], p.kv + static_cast<int64_t>(slot) * kDim + col);
      } else {
        *reinterpret_cast<uint4*>(&s.kv[r][col]) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_async_commit();
  }

  // S^T = K Q^T per m-tile: A = 16 KV rows x 32 bytes (ldmatrix), B = Q^T (heads g < 8, 4 bytes per k-step half).
  float acc[kMt][2][4];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[mt][0][e] = acc[mt][1][e] = 0.f;
  uint32_t qb[kDim / 32][2];
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    cp_async_wait_pending(kMt - 1 - mt);  // this m-tile's group (group 0 also carries the query)
    // Every thread waited for its own groups; bar.sync makes all of them visible CTA-wide (CUDA PG: __syncthreads
    // after the cp.async completion wait; a warp barrier is not documented to order another lane's cp.async writes).
    __syncthreads();
    if (mt == 0) {
#pragma unroll
      for (int ks = 0; ks < kDim / 32; ++ks) {
        qb[ks][0] = *reinterpret_cast<const uint32_t*>(&s.q[g][32 * ks + 4 * t]);
        qb[ks][1] = *reinterpret_cast<const uint32_t*>(&s.q[g][32 * ks + 16 + 4 * t]);
      }
    }
    const uint8_t* a_row = &s.kv[warp * kTw + mt * 16 + (lane % 8) + 8 * ((lane / 8) & 1)][16 * (lane / 16)];
#pragma unroll
    for (int ks = 0; ks < kDim / 32; ++ks) {
      uint32_t a[4];
      ldsm_x4(a, a_row + 32 * ks);
      mma_e4m3(acc[mt][ks & 1], a, qb[ks][0], qb[ks][1]);
    }
  }

  // Softmax statistics over the split (heads 2t, 2t+1; tokens g and g+8 of every m-tile).
  float sc[kMt][4];
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int r = warp * kTw + mt * 16 + g;
    const bool v0 = s.slot[r] >= 0, v1 = s.slot[r + 8] >= 0;
    sc[mt][0] = v0 ? (acc[mt][0][0] + acc[mt][1][0]) * p.scale_log2 : -INFINITY;
    sc[mt][1] = v0 ? (acc[mt][0][1] + acc[mt][1][1]) * p.scale_log2 : -INFINITY;
    sc[mt][2] = v1 ? (acc[mt][0][2] + acc[mt][1][2]) * p.scale_log2 : -INFINITY;
    sc[mt][3] = v1 ? (acc[mt][0][3] + acc[mt][1][3]) * p.scale_log2 : -INFINITY;
    mx0 = fmaxf(mx0, fmaxf(sc[mt][0], sc[mt][2]));
    mx1 = fmaxf(mx1, fmaxf(sc[mt][1], sc[mt][3]));
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
  }
  if (g == 0) {
    s.max[warp][2 * t] = mx0;
    s.max[warp][2 * t + 1] = mx1;
  }
  __syncthreads();  // also: every warp's KV rows have landed (each thread waited for its own groups)
  float m0 = s.max[0][2 * t], m1 = s.max[0][2 * t + 1];
#pragma unroll
  for (int w = 1; w < W; ++w) {
    m0 = fmaxf(m0, s.max[w][2 * t]);
    m1 = fmaxf(m1, s.max[w][2 * t + 1]);
  }
  const float u0 = m0 == -INFINITY ? 0.f : m0, u1 = m1 == -INFINITY ? 0.f : m1;
  float l0 = 0.f, l1 = 0.f;
  __half* ph = reinterpret_cast<__half*>(&s.p[0][0]);
  constexpr int kPh = Smem<T, W>::kPPitch / 2;
#pragma unroll
  for (int mt = 0; mt < kMt; ++mt) {
    const int r = warp * kTw + mt * 16 + g;
    const float p0 = ex2(sc[mt][0] - u0), p1 = ex2(sc[mt][1] - u1);
    const float p2 = ex2(sc[mt][2] - u0), p3 = ex2(sc[mt][3] - u1);
    l0 += p0 + p2;
    l1 += p1 + p3;
    ph[(2 * t) * kPh + r] = __float2half_rn(p0);
    ph[(2 * t + 1) * kPh + r] = __float2half_rn(p1);
    ph[(2 * t) * kPh + r + 8] = __float2half_rn(p2);
    ph[(2 * t + 1) * kPh + r + 8] = __float2half_rn(p3);
  }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, o);
    l1 += __shfl_xor_sync(0xffffffffu, l1, o);
  }
  if (g == 0) {
    s.sum[warp][2 * t] = l0;
    s.sum[warp][2 * t + 1] = l1;
  }
  __syncthreads();  // P and the partial sums visible to every warp

  if (warp >= 4) return;  // P.V and the outputs: warps 0-3 (no barrier follows)
  // U^T = V^T P^T: warp w, latent dims [128w, 128w+128) as 8 m-tiles; m-row i <-> dim 2i, m-row i+8 <-> dim 2i+1
  // inside each 16-dim block (the ldmatrix.trans pair order); K = the split's T tokens.
  float o[4][2][4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[j][0][e] = o[j][1][e] = 0.f;
  const uint8_t* v_row = &s.kv[(lane % 8) + 8 * ((lane / 8) & 1)][128 * warp + 16 * (lane / 16)];
#pragma unroll
  for (int kk = 0; kk < T / 16; ++kk) {
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s.p[g][(16 * kk + 2 * t) * 2]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s.p[g][(16 * kk + 8 + 2 * t) * 2]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t r[4];
      ldsm_x4_trans(r, v_row + 16 * kk * kPitch + 32 * j);
      uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
      fp8_pairs_to_f16(r[0], a0, a1);  // tokens 0-7: dims 2g (a0), 2g+1 (a1) of the low 16-dim block
      fp8_pairs_to_f16(r[1], a2, a3);  // tokens 8-15
      fp8_pairs_to_f16(r[2], c0, c1);  // high 16-dim block
      fp8_pairs_to_f16(r[3], c2, c3);
      mma_f16(o[j][0], a0, a1, a2, a3, b0, b1);
      mma_f16(o[j][1], c0, c1, c2, c3, b0, b1);
    }
  }

  // Outputs: U[h][dim] (h = 2t, 2t+1 < H), stats (m, l) per head.
  const int64_t base = (static_cast<int64_t>(row) * kSplits + split) * H;
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int dim = 128 * warp + 32 * j + 16 * hb + 2 * g;
      if (2 * t < H) {
        *reinterpret_cast<float2*>(p.partial + (base + 2 * t) * kLatent + dim) = make_float2(o[j][hb][0], o[j][hb][2]);
      }
      if (2 * t + 1 < H) {
        *reinterpret_cast<float2*>(p.partial + (base + 2 * t + 1) * kLatent + dim) =
            make_float2(o[j][hb][1], o[j][hb][3]);
      }
    }
  if (tid < H) {
    float m = s.max[0][tid], l = s.sum[0][tid];
#pragma unroll
    for (int w = 1; w < W; ++w) {
      m = fmaxf(m, s.max[w][tid]);
      l += s.sum[w][tid];
    }
    p.stats[base + tid] = make_float2(m, l);
  }
}

}  // namespace k31_sparse_mla6

#ifdef K31_SMLA6_PTX_INSTANTIATE
// Device-only build for PTX inspection (nvcc -ptx -DK31_SMLA6_PTX_INSTANTIATE -DK31_SMLA6_DEVICE_ONLY).
template __global__ void k31_sparse_mla6::sparse_mla6_kernel<6, 64, 4>(const __grid_constant__ k31_sparse_mla6::Params);
template __global__ void k31_sparse_mla6::sparse_mla6_kernel<6, 80, 5>(const __grid_constant__ k31_sparse_mla6::Params);
template __global__ void k31_sparse_mla6::sparse_mla6_kernel<6, 96, 6>(const __grid_constant__ k31_sparse_mla6::Params);
template __global__ void k31_sparse_mla6::sparse_mla6_kernel<6, 128, 4>(const __grid_constant__ k31_sparse_mla6::Params);
template __global__ void k31_sparse_mla6::sparse_mla6_kernel<6, 256, 4>(const __grid_constant__ k31_sparse_mla6::Params);
#endif

#ifndef K31_SMLA6_DEVICE_ONLY
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

namespace k31_sparse_mla6 {

// H heads per rank (a template argument of the module: sparse_mla6.py loads one module per head count, so only the
// five tokens-per-split instantiations of that head count are compiled).
template <int H>
struct Binding {
  static_assert(H >= 1 && H <= 8, "the heads are the n = 8 side of one MMA tile");

  // f(kernel, dynamic SMEM bytes, warps) for the instantiation serving ``tokens`` per split. The supported sizes are
  // the ones the kernel compiles for (T a multiple of 16 * W with W >= 4 warps; at most 4 m-tiles per warp).
  template <typename F>
  static void with_kernel(const int64_t tokens, F&& f) {
    using namespace sglang::host;
    if (tokens == 64) return f(sparse_mla6_kernel<H, 64, 4>, sizeof(Smem<64, 4>), 4);
    if (tokens == 80) return f(sparse_mla6_kernel<H, 80, 5>, sizeof(Smem<80, 5>), 5);
    if (tokens == 96) return f(sparse_mla6_kernel<H, 96, 6>, sizeof(Smem<96, 6>), 6);
    if (tokens == 128) return f(sparse_mla6_kernel<H, 128, 4>, sizeof(Smem<128, 4>), 4);
    if (tokens == 256) return f(sparse_mla6_kernel<H, 256, 4>, sizeof(Smem<256, 4>), 4);
    RuntimeCheck(false, "tokens per split: 64, 80, 96, 128 or 256, got ", tokens);
  }

  static void run(const tvm::ffi::TensorView q, const tvm::ffi::TensorView kv, const tvm::ffi::TensorView selected,
                  const tvm::ffi::TensorView lengths, const tvm::ffi::TensorView partial,
                  const tvm::ffi::TensorView stats, const double scale_log2, const int64_t tokens) {
    using namespace sglang::host;
    const int64_t rows = selected.size(0);
    const int64_t heads = partial.size(2);
    RuntimeCheck(heads == H, "sparse MLA core built for ", H, " heads, partial has ", heads);
    RuntimeCheck(tokens == 64 || tokens == 80 || tokens == 96 || tokens == 128 || tokens == 256,
                 "tokens per split: 64, 80, 96, 128 or 256");
    const int64_t splits = (kTopK + tokens - 1) / tokens;
    RuntimeCheck(rows >= 1 && rows <= 65535, "rows (grid y)");
    RuntimeCheck(q.size(0) >= rows && q.stride(0) % 16 == 0 && q.stride(0) >= heads * kDim, "query [rows, H, 576]");
    RuntimeCheck(selected.size(1) == kTopK && selected.stride(1) == 1, "selected [rows, 2048] int32");
    RuntimeCheck(lengths.size(0) >= rows, "lengths [rows]");
    RuntimeCheck(kv.ndim() == 1 && kv.stride(0) == 1 && kv.size(0) % kDim == 0, "kv pool: flat uint8 [slots * 576]");
    RuntimeCheck(partial.ndim() == 4 && partial.size(0) == rows && partial.size(1) == splits &&
                     partial.size(3) == kLatent && partial.stride(3) == 1 && partial.stride(2) == kLatent &&
                     partial.stride(1) == heads * kLatent && partial.stride(0) == splits * heads * kLatent,
                 "partial [rows, C, H, 512] contiguous");
    RuntimeCheck(stats.ndim() == 4 && stats.size(0) == rows && stats.size(1) == splits && stats.size(2) == heads &&
                     stats.size(3) == 2 && stats.stride(3) == 1 && stats.stride(2) == 2 && stats.stride(1) == heads * 2 &&
                     stats.stride(0) == splits * heads * 2,
                 "stats [rows, C, H, 2] contiguous");
    RuntimeCheck(q.ndim() == 2 && q.stride(1) == 1 && lengths.stride(0) == 1, "query rows / lengths layouts");
    RuntimeCheck(reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0,
                 "16-byte aligned query / pool");
    Params p{static_cast<const uint8_t*>(q.data_ptr()),
             static_cast<const uint8_t*>(kv.data_ptr()),
             static_cast<const int32_t*>(selected.data_ptr()),
             static_cast<const int32_t*>(lengths.data_ptr()),
             static_cast<float*>(partial.data_ptr()),
             static_cast<float2*>(stats.data_ptr()),
             q.stride(0),
             selected.stride(0),
             kv.size(0) / kDim,
             static_cast<float>(scale_log2)};
    with_kernel(tokens, [&](auto kernel, size_t bytes, int warps) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      LaunchKernel(dim3(static_cast<unsigned>(splits), static_cast<unsigned>(rows)), 32 * warps, kv.device(), bytes)
          .config({.use_pdl = true})(kernel, p);
    });
  }

  // run() launches on tvm-ffi's env stream (LaunchKernel resolves it from kv's device); the fold launches on
  // ``expected_stream`` (verify.py: torch's current stream). This variant compares the two first and launches
  // nothing when they differ, so no partial is written and no dependent is released. sparse_mla6.py calls it on the
  // first launch per device and per graph capture; every other launch is run().
  static void run_checked(const tvm::ffi::TensorView q, const tvm::ffi::TensorView kv,
                          const tvm::ffi::TensorView selected, const tvm::ffi::TensorView lengths,
                          const tvm::ffi::TensorView partial, const tvm::ffi::TensorView stats,
                          const double scale_log2, const int64_t tokens, const int64_t expected_stream) {
    using namespace sglang::host;
    const int64_t launch_stream = reinterpret_cast<int64_t>(LaunchKernel::resolve_device(kv.device()));
    RuntimeCheck(launch_stream == expected_stream, "sparse MLA stream check: tvm-ffi launch stream ", launch_stream,
                 " != dependent stream ", expected_stream, "; sparse MLA core not launched");
    run(q, kv, selected, lengths, partial, stats, scale_log2, tokens);
  }

  // CTAs of the ``tokens``-per-split instantiation resident per SM on the current device (the CUDA occupancy
  // calculator: dynamic SMEM, registers and threads of the compiled kernel). sparse_mla6.py reads it to size the grid
  // to one wave.
  static int64_t resident(const int64_t tokens) {
    int blocks = 0;
    with_kernel(tokens, [&](auto kernel, size_t bytes, int warps) {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
      CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 32 * warps, bytes));
    });
    return blocks;
  }
};

}  // namespace k31_sparse_mla6
#endif
