// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// PyTorch C++/CUDA extension for TP8 MNNVL Fused 1-Shot AR + Single-Pass mHC
// + Deferred MoE Finalize + Shared-Add, and Fused 8-Rank AR + Residual + RMSNorm
// on GB300 SM103 across 2 trays.

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#include "oneshot_mnnvl_tp8_sm103.cuh"

namespace {

inline int pick_splits_k_tp8(int M) {
    if (M <= 6)  return 32;
    if (M <= 12) return 16;
    if (M <= 24) return 8;
    return 4;  // 25..32
}

struct MnnvlRingState {
    bool initialized = false;
    int rank = 0;
    int max_m = 0;
    int64_t lane_stride_u4 = 0;
    int64_t slot_stride_u4 = 0;
    uint4* my_sentinel_buf = nullptr;
    uint4* mc_sentinel_buf = nullptr;
    uint4* peer_sentinel_buf[8] = {nullptr};
    uint4* my_mm_buf = nullptr;
    uint4* mc_mm_buf = nullptr;
    uint32_t* my_mm_flags = nullptr;
    uint32_t* mc_mm_flags = nullptr;
};

static MnnvlRingState g_rings[4];

__global__ void fill_u32_kernel(uint32_t* ptr, int64_t n_u32, uint32_t val) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u32) ptr[idx] = val;
}

inline int64_t align_up(int64_t x, int64_t a) {
    return ((x + a - 1) / a) * a;
}

}  // namespace

int64_t ring_bytes_required(int64_t max_m) {
    TORCH_CHECK(max_m >= 1 && max_m <= 64, "max_m must be in [1, 64]");
    const int64_t lane_u4 = max_m * oneshot_mnnvl_tp8::kRowVecs;
    const int64_t sentinel_bytes = align_up(4 * 8 * lane_u4 * static_cast<int64_t>(sizeof(uint4)), 4096);
    const int64_t mm_bytes = align_up(4 * lane_u4 * static_cast<int64_t>(sizeof(uint4)), 4096);
    const int64_t flag_bytes = align_up(4 * max_m * static_cast<int64_t>(sizeof(uint32_t)), 4096);
    return sentinel_bytes + mm_bytes + flag_bytes;
}

void init_mnnvl_ring(
    int64_t ring_id,
    int64_t rank,
    int64_t max_m,
    const std::vector<int64_t>& peer_ptrs,
    int64_t mcast_ptr) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(rank >= 0 && rank < 8, "rank must be in [0, 7]");
    TORCH_CHECK(max_m >= 1 && max_m <= 64, "max_m must be in [1, 64]");
    TORCH_CHECK(peer_ptrs.size() == 8, "need exactly 8 MNNVL peer pointers");

    const int64_t lane_u4 = max_m * oneshot_mnnvl_tp8::kRowVecs;
    const int64_t sentinel_bytes = align_up(4 * 8 * lane_u4 * static_cast<int64_t>(sizeof(uint4)), 4096);
    const int64_t mm_bytes = align_up(4 * lane_u4 * static_cast<int64_t>(sizeof(uint4)), 4096);

    MnnvlRingState& st = g_rings[ring_id];
    st.rank = static_cast<int>(rank);
    st.max_m = static_cast<int>(max_m);
    st.lane_stride_u4 = lane_u4;
    st.slot_stride_u4 = 8 * lane_u4;

    for (int r = 0; r < 8; ++r) {
        TORCH_CHECK(peer_ptrs[r] != 0 && (peer_ptrs[r] % 16 == 0), "bad peer_ptr at rank ", r);
        st.peer_sentinel_buf[r] = reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_ptrs[r]));
    }
    st.my_sentinel_buf = st.peer_sentinel_buf[st.rank];
    st.mc_sentinel_buf = reinterpret_cast<uint4*>(static_cast<uintptr_t>(mcast_ptr));

    uintptr_t my_base = static_cast<uintptr_t>(peer_ptrs[st.rank]);
    uintptr_t mc_base = static_cast<uintptr_t>(mcast_ptr);
    st.my_mm_buf = reinterpret_cast<uint4*>(my_base + static_cast<uintptr_t>(sentinel_bytes));
    st.mc_mm_buf = (mc_base != 0) ? reinterpret_cast<uint4*>(mc_base + static_cast<uintptr_t>(sentinel_bytes)) : nullptr;
    st.my_mm_flags = reinterpret_cast<uint32_t*>(my_base + static_cast<uintptr_t>(sentinel_bytes + mm_bytes));
    st.mc_mm_flags = (mc_base != 0) ? reinterpret_cast<uint32_t*>(mc_base + static_cast<uintptr_t>(sentinel_bytes + mm_bytes)) : nullptr;

    // Initialize local sentinel region to -0.0bf16 sentinel (0x80008000) and flags to 0
    const int64_t sentinel_u32 = (4 * 8 * lane_u4) * 4;
    const int threads = 256;
    const int blocks = static_cast<int>((sentinel_u32 + threads - 1) / threads);
    fill_u32_kernel<<<blocks, threads>>>(reinterpret_cast<uint32_t*>(st.my_sentinel_buf), sentinel_u32, oneshot_mnnvl_tp8::kSentU32);
    fill_u32_kernel<<<1, 256>>>(st.my_mm_flags, 4 * max_m, 0u);
    cudaError_t err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "init_mnnvl_ring sync failed: ", cudaGetErrorString(err));
    st.initialized = true;
}

void reset_mnnvl_ring(int64_t ring_id) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    MnnvlRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.initialized, "ring not initialized");
    const int64_t sentinel_u32 = (4 * 8 * st.lane_stride_u4) * 4;
    const int threads = 256;
    const int blocks = static_cast<int>((sentinel_u32 + threads - 1) / threads);
    fill_u32_kernel<<<blocks, threads>>>(reinterpret_cast<uint32_t*>(st.my_sentinel_buf), sentinel_u32, oneshot_mnnvl_tp8::kSentU32);
    fill_u32_kernel<<<1, 256>>>(st.my_mm_flags, 4 * st.max_m, 0u);
    cudaError_t err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "reset_mnnvl_ring sync failed: ", cudaGetErrorString(err));
}

void oneshot_tp8_ar_mhc_run(
    int64_t ring_id,
    int64_t mode,
    const torch::Tensor& x_local,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(x_local.size(0));
    if (M == 0) return;

    const MnnvlRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.initialized, "MNNVL ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    if (mode == 0 || mode == 2) {
        TORCH_CHECK(st.mc_sentinel_buf != nullptr, "multicast pointer required for mode ", mode);
    }

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_tp8(M);

    oneshot_mnnvl_tp8::OneshotTp8ArMhcParams p{};
    p.x_local = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr<at::BFloat16>());
    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    p.my_sentinel_buf = st.my_sentinel_buf;
    p.mc_sentinel_buf = st.mc_sentinel_buf;
    for (int r = 0; r < 8; ++r) p.peer_sentinel_buf[r] = st.peer_sentinel_buf[r];
    p.my_mm_buf = st.my_mm_buf;
    p.mc_mm_buf = st.mc_mm_buf;
    p.my_mm_flags = st.my_mm_flags;
    p.mc_mm_flags = st.mc_mm_flags;
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.lane_stride_u4 = st.lane_stride_u4;
    p.slot_stride_u4 = st.slot_stride_u4;
    p.rank = st.rank;
    p.max_m = st.max_m;
    p.M = M;
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_mnnvl_tp8::launch_oneshot_tp8_ar_mhc(p, static_cast<int>(mode), splits_k, use_pdl, 0, stream);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_tp8_ar_mhc failed: ", cudaGetErrorString(err));
}

void oneshot_tp8_deferred_moe_ar_mhc_run(
    int64_t ring_id,
    int64_t mode,
    const torch::Tensor& moe_routed,
    const torch::Tensor& moe_weights,
    const torch::Tensor& moe_perm_idx,
    const c10::optional<torch::Tensor>& moe_shared,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(moe_weights.size(0));
    if (M == 0) return;

    const MnnvlRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.initialized, "MNNVL ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(moe_weights.scalar_type() == torch::kFloat32 || moe_weights.scalar_type() == torch::kBFloat16,
                "moe_weights must be fp32 or bf16");
    if (mode == 0 || mode == 2) {
        TORCH_CHECK(st.mc_sentinel_buf != nullptr, "multicast pointer required for mode ", mode);
    }

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_tp8(M);

    oneshot_mnnvl_tp8::OneshotTp8ArMhcParams p{};
    p.moe_routed = reinterpret_cast<const __nv_bfloat16*>(moe_routed.data_ptr<at::BFloat16>());
    p.moe_weights = moe_weights.data_ptr();
    p.moe_perm_idx = moe_perm_idx.data_ptr<int32_t>();
    p.moe_shared = moe_shared.has_value()
        ? reinterpret_cast<const __nv_bfloat16*>(moe_shared->data_ptr<at::BFloat16>())
        : nullptr;
    p.moe_top_k = static_cast<int>(moe_weights.size(1));
    p.moe_weights_fp32 = (moe_weights.scalar_type() == torch::kFloat32) ? 1 : 0;
    p.moe_weights_row_stride = static_cast<int>(moe_weights.stride(0));
    p.moe_perm_row_stride = static_cast<int>(moe_perm_idx.stride(0));

    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    p.my_sentinel_buf = st.my_sentinel_buf;
    p.mc_sentinel_buf = st.mc_sentinel_buf;
    for (int r = 0; r < 8; ++r) p.peer_sentinel_buf[r] = st.peer_sentinel_buf[r];
    p.my_mm_buf = st.my_mm_buf;
    p.mc_mm_buf = st.mc_mm_buf;
    p.my_mm_flags = st.my_mm_flags;
    p.mc_mm_flags = st.mc_mm_flags;
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.lane_stride_u4 = st.lane_stride_u4;
    p.slot_stride_u4 = st.slot_stride_u4;
    p.rank = st.rank;
    p.max_m = st.max_m;
    p.M = M;
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_mnnvl_tp8::launch_oneshot_tp8_ar_mhc(p, static_cast<int>(mode), splits_k, use_pdl, 1, stream);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_tp8_ar_mhc(deferred_moe) failed: ", cudaGetErrorString(err));
}

void oneshot_tp8_deferred_fp32_ar_mhc_run(
    int64_t ring_id,
    int64_t mode,
    torch::Tensor& moe_fp32,
    const c10::optional<torch::Tensor>& moe_shared,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(moe_fp32.size(0));
    if (M == 0) return;

    const MnnvlRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.initialized, "MNNVL ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(moe_fp32.scalar_type() == torch::kFloat32, "moe_fp32 must be fp32");
    if (mode == 0) {
        TORCH_CHECK(st.mc_sentinel_buf != nullptr, "multicast pointer required for mode ", mode);
    }

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_tp8(M);

    oneshot_mnnvl_tp8::OneshotTp8ArMhcParams p{};
    p.x_local = nullptr;
    p.moe_fp32 = moe_fp32.data_ptr<float>();
    p.moe_shared = (moe_shared.has_value() && moe_shared->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(moe_shared->data_ptr<at::BFloat16>())
        : nullptr;
    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    p.my_sentinel_buf = st.my_sentinel_buf;
    p.mc_sentinel_buf = st.mc_sentinel_buf;
    for (int r = 0; r < 8; ++r) p.peer_sentinel_buf[r] = st.peer_sentinel_buf[r];
    p.my_mm_buf = st.my_mm_buf;
    p.mc_mm_buf = st.mc_mm_buf;
    p.my_mm_flags = st.my_mm_flags;
    p.mc_mm_flags = st.mc_mm_flags;
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.lane_stride_u4 = st.lane_stride_u4;
    p.slot_stride_u4 = st.slot_stride_u4;
    p.rank = st.rank;
    p.max_m = st.max_m;
    p.M = M;
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_mnnvl_tp8::launch_oneshot_tp8_ar_mhc(p, static_cast<int>(mode), splits_k, use_pdl, 2, stream);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_tp8_ar_mhc(deferred_fp32) failed: ", cudaGetErrorString(err));
}

void oneshot_tp8_ar_rmsnorm_run(
    int64_t ring_id,
    int64_t mode,
    const torch::Tensor& x_local,
    const c10::optional<torch::Tensor>& residual_in,
    const torch::Tensor& norm_weight,
    torch::Tensor& x_normed,
    const c10::optional<torch::Tensor>& residual_out,
    torch::Tensor& row_steps,
    double norm_eps,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(x_local.size(0));
    if (M == 0) return;

    const MnnvlRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.initialized, "MNNVL ring not initialized");
    TORCH_CHECK(M <= st.max_m, "M exceeds max_m");
    if (mode == 0 || mode == 2) {
        TORCH_CHECK(st.mc_sentinel_buf != nullptr, "multicast pointer required for mode ", mode);
    }

    const bool has_res = residual_in.has_value();
    oneshot_mnnvl_tp8::ArRmsNormTp8Params p{};
    p.x_local = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr<at::BFloat16>());
    p.residual_in = has_res ? reinterpret_cast<const __nv_bfloat16*>(residual_in->data_ptr<at::BFloat16>()) : nullptr;
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.residual_out = has_res ? reinterpret_cast<__nv_bfloat16*>(residual_out->data_ptr<at::BFloat16>()) : nullptr;
    p.my_sentinel_buf = st.my_sentinel_buf;
    p.mc_sentinel_buf = st.mc_sentinel_buf;
    for (int r = 0; r < 8; ++r) p.peer_sentinel_buf[r] = st.peer_sentinel_buf[r];
    p.my_mm_buf = st.my_mm_buf;
    p.mc_mm_buf = st.mc_mm_buf;
    p.my_mm_flags = st.my_mm_flags;
    p.mc_mm_flags = st.mc_mm_flags;
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.lane_stride_u4 = st.lane_stride_u4;
    p.slot_stride_u4 = st.slot_stride_u4;
    p.rank = st.rank;
    p.max_m = st.max_m;
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.norm_eps = static_cast<float>(norm_eps);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_mnnvl_tp8::launch_ar_rmsnorm_tp8(p, M, static_cast<int>(mode), has_res, use_pdl, stream);
    TORCH_CHECK(err == cudaSuccess, "launch_ar_rmsnorm_tp8 failed: ", cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ring_bytes_required", &ring_bytes_required, "Required symmetric buffer bytes for 8-rank MNNVL ring");
    m.def("init_mnnvl_ring", &init_mnnvl_ring, "Initialize 8-rank MNNVL ring from symmetric memory peer+mcast pointers");
    m.def("reset_mnnvl_ring", &reset_mnnvl_ring, "Reset 8-rank MNNVL ring sentinels and multimem flags");
    m.def("oneshot_tp8_ar_mhc_run", &oneshot_tp8_ar_mhc_run, "TP8 MNNVL Fused 1-Shot AR + mHC Boundary");
    m.def("oneshot_tp8_deferred_moe_ar_mhc_run", &oneshot_tp8_deferred_moe_ar_mhc_run, "TP8 MNNVL Deferred MoE Finalize + Shared + AR + mHC");
    m.def("oneshot_tp8_deferred_fp32_ar_mhc_run", &oneshot_tp8_deferred_fp32_ar_mhc_run, "TP8 MNNVL Deferred FP32 Zero + Shared + AR + mHC");
    m.def("oneshot_tp8_ar_rmsnorm_run", &oneshot_tp8_ar_rmsnorm_run, "TP8 MNNVL Fused 1-Shot AR + (Residual) + RMSNorm(4096)");
}
