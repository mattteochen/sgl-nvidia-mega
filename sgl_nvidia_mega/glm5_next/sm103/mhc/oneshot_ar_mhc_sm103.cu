// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// PyTorch C++/CUDA extension for fused 1-shot rotating-sentinel AR + mHC Boundary & AR + RMSNorm
// with IPC P2P ring handle setup on GB300 SM103 (TP2 & TP4).

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#include "oneshot_ar_mhc_sm103.cuh"

namespace {

inline int pick_splits_k_oneshot(int M) {
    if (M <= 8)  return 32;
    if (M <= 16) return 16;
    if (M <= 32) return 8;
    return 4;
}

struct IpcRingState {
    int rank = 0;
    int world_size = 0;
    int max_m = 0;
    int64_t slot_stride_u4 = 0;
    int64_t lane_stride_u4 = 0;
    uint4* my_buf = nullptr;
    void* owned_my_buf = nullptr;
    uint4* peer_buf[3] = {nullptr, nullptr, nullptr};
    std::vector<void*> opened_ptrs;
};

static IpcRingState g_rings[4];  // support multiple independent rings (e.g. mHC vs eh_proj)

__global__ void fill_sentinel_u32_kernel(uint32_t* ptr, int64_t n_u32) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u32) ptr[idx] = oneshot_ar_mhc::kSentU32;
}

}  // namespace

torch::Tensor alloc_ipc_ring_buf(int64_t ring_id, int64_t world_size, int64_t max_m) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(world_size == 2 || world_size == 4, "world_size must be 2 or 4");
    IpcRingState& st = g_rings[ring_id];
    if (st.owned_my_buf != nullptr) {
        cudaFree(st.owned_my_buf);
        st.owned_my_buf = nullptr;
    }
    const int64_t lanes = (world_size == 2) ? 1 : 3;
    const int64_t n_u4 = 4 * lanes * max_m * oneshot_ar_mhc::kRowVecs;
    const size_t n_bytes = static_cast<size_t>(n_u4) * sizeof(uint4);
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, n_bytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMalloc failed: ", cudaGetErrorString(err));
    // Initialize all 4 slots to -0.0bf16 sentinel (0x80008000)
    const int64_t n_u32 = n_u4 * 4;
    const int threads = 256;
    const int blocks = static_cast<int>((n_u32 + threads - 1) / threads);
    fill_sentinel_u32_kernel<<<blocks, threads>>>(reinterpret_cast<uint32_t*>(ptr), n_u32);
    err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "fill_sentinel sync failed: ", cudaGetErrorString(err));

    st.owned_my_buf = ptr;
    st.my_buf = reinterpret_cast<uint4*>(ptr);

    cudaIpcMemHandle_t handle{};
    err = cudaIpcGetMemHandle(&handle, ptr);
    TORCH_CHECK(err == cudaSuccess, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
    auto out = torch::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))}, torch::kUInt8);
    std::memcpy(out.data_ptr<uint8_t>(), &handle, sizeof(cudaIpcMemHandle_t));
    return out;
}

void init_ipc_ring(
    int64_t ring_id,
    int64_t rank,
    int64_t world_size,
    int64_t max_m,
    const std::vector<torch::Tensor>& all_handles) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(world_size == 2 || world_size == 4, "world_size must be 2 or 4");
    TORCH_CHECK(static_cast<int64_t>(all_handles.size()) == world_size, "need world_size handles");

    IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.owned_my_buf != nullptr, "call alloc_ipc_ring_buf first");
    for (void* ptr : st.opened_ptrs) {
        if (ptr != nullptr) cudaIpcCloseMemHandle(ptr);
    }
    st.opened_ptrs.clear();

    // Enable P2P access with all visible peers on tray
    int dev = 0;
    int num_devs = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceCount(&num_devs);
    for (int peer = 0; peer < num_devs; ++peer) {
        if (peer == dev) continue;
        int can = 0;
        cudaDeviceCanAccessPeer(&can, dev, peer);
        if (can) {
            cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
            if (e != cudaSuccess) cudaGetLastError();
        }
    }

    st.rank = static_cast<int>(rank);
    st.world_size = static_cast<int>(world_size);
    st.max_m = static_cast<int>(max_m);
    st.my_buf = reinterpret_cast<uint4*>(st.owned_my_buf);
    st.lane_stride_u4 = static_cast<int64_t>(max_m) * oneshot_ar_mhc::kRowVecs;
    st.slot_stride_u4 = (world_size == 2) ? st.lane_stride_u4 : (3 * st.lane_stride_u4);

    // Open remote peers in cyclic send order: (rank + 1) % W, (rank + 2) % W, ...
    for (int d = 1; d < world_size; ++d) {
        int peer_rank = (st.rank + d) % st.world_size;
        const auto& h_t = all_handles[peer_rank].cpu().contiguous();
        TORCH_CHECK(h_t.numel() == sizeof(cudaIpcMemHandle_t), "bad IPC handle size");
        cudaIpcMemHandle_t handle{};
        std::memcpy(&handle, h_t.data_ptr<uint8_t>(), sizeof(cudaIpcMemHandle_t));
        void* peer_ptr = nullptr;
        cudaError_t err = cudaIpcOpenMemHandle(&peer_ptr, handle, cudaIpcMemLazyEnablePeerAccess);
        TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle failed for peer ", peer_rank, ": ", cudaGetErrorString(err));
        st.peer_buf[d - 1] = reinterpret_cast<uint4*>(peer_ptr);
        st.opened_ptrs.push_back(peer_ptr);
    }
}

void oneshot_ar_mhc_run(
    int64_t ring_id,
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

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4, "ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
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
    p.my_buf = st.my_buf;
    p.peer_buf[0] = st.peer_buf[0];
    p.peer_buf[1] = st.peer_buf[1];
    p.peer_buf[2] = st.peer_buf[2];
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_ar_mhc::launch_oneshot_ar_mhc(p, st.world_size, splits_k, use_pdl, stream, false);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc failed: ", cudaGetErrorString(err));
}

void oneshot_deferred_moe_ar_mhc_run(
    int64_t ring_id,
    const torch::Tensor& routed_output,
    const torch::Tensor& expert_weights,
    const torch::Tensor& permuted_indices,
    const c10::optional<torch::Tensor>& shared_output,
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
    const int M = static_cast<int>(expert_weights.size(0));
    if (M == 0) return;

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4, "ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int top_k = static_cast<int>(expert_weights.size(1));
    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
    p.x_local = nullptr;
    p.moe_routed = reinterpret_cast<const __nv_bfloat16*>(routed_output.data_ptr<at::BFloat16>());
    p.moe_weights_fp32 = (expert_weights.scalar_type() == torch::kFloat32) ? 1 : 0;
    p.moe_weights = p.moe_weights_fp32
        ? static_cast<const void*>(expert_weights.data_ptr<float>())
        : static_cast<const void*>(expert_weights.data_ptr<at::BFloat16>());
    p.moe_perm_idx = permuted_indices.data_ptr<int32_t>();
    p.moe_shared = (shared_output.has_value() && shared_output->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(shared_output->data_ptr<at::BFloat16>())
        : nullptr;
    p.moe_top_k = top_k;
    p.moe_weights_row_stride = static_cast<int>(expert_weights.stride(0));
    p.moe_perm_row_stride = static_cast<int>(permuted_indices.stride(0));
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
    p.my_buf = st.my_buf;
    p.peer_buf[0] = st.peer_buf[0];
    p.peer_buf[1] = st.peer_buf[1];
    p.peer_buf[2] = st.peer_buf[2];
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_ar_mhc::launch_oneshot_ar_mhc(p, st.world_size, splits_k, use_pdl, stream, 1);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc(deferred_moe) failed: ", cudaGetErrorString(err));
}

void oneshot_deferred_fp32_ar_mhc_run(
    int64_t ring_id,
    torch::Tensor& moe_fp32,
    const c10::optional<torch::Tensor>& shared_output,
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

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4, "ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(moe_fp32.scalar_type() == torch::kFloat32, "moe_fp32 must be fp32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
    p.x_local = nullptr;
    p.moe_fp32 = moe_fp32.data_ptr<float>();
    p.moe_shared = (shared_output.has_value() && shared_output->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(shared_output->data_ptr<at::BFloat16>())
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
    p.my_buf = st.my_buf;
    p.peer_buf[0] = st.peer_buf[0];
    p.peer_buf[1] = st.peer_buf[1];
    p.peer_buf[2] = st.peer_buf[2];
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_ar_mhc::launch_oneshot_ar_mhc(p, st.world_size, splits_k, use_pdl, stream, 2);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc(deferred_fp32) failed: ", cudaGetErrorString(err));
}

void oneshot_ar_rmsnorm_run(
    int64_t ring_id,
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

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4, "ring not initialized");
    TORCH_CHECK(M <= st.max_m, "M exceeds max_m");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const bool has_res = residual_in.has_value();
    oneshot_ar_mhc::ArRmsNormParams p{};
    p.x_local = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr<at::BFloat16>());
    p.residual_in = has_res ? reinterpret_cast<const __nv_bfloat16*>(residual_in->data_ptr<at::BFloat16>()) : nullptr;
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.residual_out = has_res ? reinterpret_cast<__nv_bfloat16*>(residual_out->data_ptr<at::BFloat16>()) : nullptr;
    p.my_buf = st.my_buf;
    p.peer_buf[0] = st.peer_buf[0];
    p.peer_buf[1] = st.peer_buf[1];
    p.peer_buf[2] = st.peer_buf[2];
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.norm_eps = static_cast<float>(norm_eps);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_ar_mhc::launch_ar_rmsnorm(p, M, st.world_size, has_res, use_pdl, stream);
    TORCH_CHECK(err == cudaSuccess, "launch_ar_rmsnorm failed: ", cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_ipc_ring_buf", &alloc_ipc_ring_buf, "Allocate cudaMalloc IPC ring buffer and return handle");
    m.def("init_ipc_ring", &init_ipc_ring, "Initialize P2P rotating-sentinel IPC ring");
    m.def("oneshot_ar_mhc_run", &oneshot_ar_mhc_run, "Fused 1-shot AR + mHC Boundary");
    m.def("oneshot_deferred_moe_ar_mhc_run", &oneshot_deferred_moe_ar_mhc_run, "Fused Deferred MoE Finalize + AR + mHC Boundary");
    m.def("oneshot_deferred_fp32_ar_mhc_run", &oneshot_deferred_fp32_ar_mhc_run, "Fused Deferred FP32 Zero + Shared + AR + mHC Boundary");
    m.def("oneshot_ar_rmsnorm_run", &oneshot_ar_rmsnorm_run, "Fused 1-shot AR + RMSNorm(4096)");
}
