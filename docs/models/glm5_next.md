# GLM-5.3-Flash (NVFP4)

| GPU | Tensor parallel | Coverage |
| --- | --- | --- |
| GB300 (SM103) | 2; 4; 8 (one tray for TP2/TP4, two trays of one NVLink domain for TP8) | Target forward steps within each slot's token width (verify, decode, and short prefill: persistent NVFP4 MoE for `M <= 16` with exact `swiglu_limit=10.0`, fused 1-shot sentinel AllReduce + single-pass 4-stream mHC for `M <= 32`, calibrated `H=4096` BF16 TGV GEMM dispatch for `M <= 64`), ReplaySSM KDA target verify (`kda_cluster`), and pure-BF16 NextN draft helpers (`draft`) |

Long prefills and steps outside each slot's covered width run SGLang's standard path; every hand-back from an active slot logs its reason once on TP rank 0.

## Requirements

- GB300 (SM103) at TP2, TP4 (one tray) or TP8 (two trays of one NVLink domain)
- CuTe DSL (`nvidia-cutlass-dsl` 4.8.0), FlashInfer, and the CUDA Python bindings (`cuda.bindings`)
- Full decode CUDA graphs enabled (eager steps are allowed only under `SGLANG_NVIDIA_MEGAKERNEL_PARITY=1`)
- Precision invariants enforced at startup and model load (missing or mismatched values fail fast):
  - exact `swiglu_limit=10.0` in FP32 registers (`gate = min(gate, 10.0)`, `up = clamp(up, -10.0, 10.0)`)
  - FP8 KV cache (`--kv-cache-dtype fp8_e4m3`) and FP32 KDA recurrent state (`--mamba-ssm-dtype float32`)
  - pure-BF16 NextN draft weights, activations, and LM head (`SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE=0`, `SGLANG_GLM_NEXTN_MOE_PTPC=0`)

## Launch

GLM-5.3-Flash NVFP4 on 4 x GB300 (TP4) — all slots engage directly under `--enable-nvidia-megakernel` with no extra environment flags required:

```bash
python -m sglang.launch_server \
  --model-path nvidia/GLM-5.3-Flash-NVFP4 \
  --trust-remote-code \
  --tp-size 4 \
  --kv-cache-dtype fp8_e4m3 \
  --mamba-ssm-dtype float32 \
  --dsa-decode-backend trtllm \
  --moe-runner-backend flashinfer_trtllm \
  --speculative-algorithm EAGLE --speculative-num-steps 4 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 5 \
  --enable-linear-replayssm-spec \
  --enable-nvidia-megakernel
```

On two GB300 trays (TP8), pass `--tp-size 8 --nnodes 2 --node-rank <0|1> --dist-init-addr <tray-0 host>:<port>`.

## Components

| Slot | Coverage | Kernel | Numerics |
| --- | --- | --- | --- |
| `moe_flash` | Any target step with `M <= 16` | Persistent SM103 NVFP4 MoE (`sm103/moe/`, `E=288`, `H=4096`, `inter in {256, 512, 1024}`) with exact FP32 `swiglu_limit=10.0`, in-SMEM top-8 sigmoid routing, and deferred FP32 atomic output | tolerance (`glm5_next/spec.py`) |
| `oneshot_ar_mhc` | Any target step with `M <= 32` | Fused 1-shot rotating-sentinel IPC (TP2/TP4) or MNNVL multicast `MCAST_1SHOT` (TP8) AllReduce + single-pass 4-stream Sinkhorn-Knopp mHC boundary with in-place FP32 MoE zeroing and `BuildContext.deadline_s` fail-stop waits | tolerance (`glm5_next/spec.py`) |
| `kda_cluster` | ReplaySSM target verify | SM103 CTA-cluster KDA (`sm103/kda/`, `H_local in {8, 16, 32, 64}`, cluster `C in {2, 4, 8}`, `lower_bound=-5.0`, FP32 recurrent state) with automatic C=1 fall-through at large batch | tolerance (`glm5_next/spec.py`) |
| `gemm_tgv` | Any BF16 GEMM with `M <= 64` | Calibrated GB300 SM103 `H=4096` BF16 TGV / cuBLAS dispatch table (`sm103/gemm_plan.py`) for `kda_qkvbfg`, `kda_o_proj`, `mla_q_b`, `shared_gate_up`, `eh_proj`, and `lm_head` | tolerance (`glm5_next/sm103/gemm_plan.py`) |
| `draft` | NextN draft decode / extend | Pure-BF16 NextN draft helpers (`sm103/draft/`): dual-half SM103 EH RMSNorm, bit-exact draft-extend row-select, and TP2/TP4 row-parallel BF16 `eh_proj` | tolerance (`glm5_next/draft.py`) |

`SGLANG_NVIDIA_MEGAKERNEL_SLOTS` (comma-separated) overrides the active slot list for tests and bisecting; an empty value disables all slots and runs SGLang's standard path. Unknown slot names stop the server at startup.

## Tests

- CPU unit tests (`test/unit/test_glm5_next.py`) cover plugin registration, topology and ISA admission/refusal, precision invariants (including rejecting missing/mismatched `swiglu_limit`, FP8 KV, FP32 SSM state, pure-BF16 draft weights), slot handling, CUDA-graph guards, fail-stop deadline propagation, scoped JIT build environment, every hook hand-back reason and rank-0 once-only logging, live hook activation/inertness, architecture-selected GEMM and KDA cluster planners, and SM103 directory isolation.
- SGLang contract checks (`test/unit/test_contract.py`) verify every `SGLANG_READS` declaration and built-object hook surface statically.
- GPU E2E accuracy tests (`test/e2e/test_glm5_next_server.py`, registered in `test/e2e/ci_models.yaml` under `glm5_next`) run paired baseline vs `--enable-nvidia-megakernel` comparisons on GB300 (`nvidia/GLM-5.3-Flash-NVFP4`) at TP4, TP2 (same 4-GPU runner), and TP8 (when 8 GPUs are present), asserting live activation of every target and draft slot, short-prefill (`<= 16` tokens) parity, GSM8K accuracy parity, and speculative acceptance length parity.
- GPU E2E performance test (`test/e2e/test_glm5_next_perf.py`, registered in `test/e2e/ci_models.yaml` under `glm5_next`) runs repeated `benchmark/static_table.py` passes (mean and half-range spread across passes) for baseline vs `--enable-nvidia-megakernel` across covered and boundary concurrencies.
