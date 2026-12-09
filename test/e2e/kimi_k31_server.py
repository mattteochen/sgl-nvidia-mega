# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The Kimi K3.1 servers the paired tests score: GB300, TP16 over four hosts of four GPUs,
DFlash with the Domino corrector drafter, one request at a time.

The setup needs four hosts, which SGLang's GPU CI runner (one four-GPU host) cannot hold,
so the servers are launched by hand and the tests score a server that is already up
(``URL``). Each arm is launched on its own, one after the other, with the same arguments;
the candidate adds ``--enable-nvidia-megakernel``. On host ``r`` of 0-3, with ``ENV`` set:

    python -m sglang.launch_server --model-path $MODEL --speculative-draft-model-path $DRAFT \\
        $(python -c "import kimi_k31_server as s; print(' '.join(s.ARGS))") \\
        --nnodes 4 --node-rank r --dist-init-addr <host 0>:20000 [--enable-nvidia-megakernel]

Every argument below is part of the compared configuration: change it in both arms or in
neither."""

import os

MODEL = os.environ.get(
    "SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH", "moonshotai/Kimi-K3.1-Pro"
)
DRAFT = os.environ.get(
    "SGLANG_NVIDIA_MEGAKERNEL_E2E_DRAFT_PATH", "RadixArk/Kimi-K3.1-Dflash2-Preview-v2"
)
# The running server to score (rank 0's HTTP address)
URL = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_URL")
# Where each arm's results are kept until both are in (one JSON file per arm and test)
RESULTS = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_RESULTS")
# A performance launch that forced the speculative acceptance (SGLANG_SIMULATE_ACC_LEN on
# every host) declares it here, so the numbers carry it; accuracy refuses such a server.
SIMULATED_ACCEPTANCE = os.environ.get(
    "SGLANG_NVIDIA_MEGAKERNEL_E2E_SIMULATED_ACCEPTANCE", ""
)
# The launch environment on every host, both arms: SGLang's own K3.1 GB300 DFlash settings
# (fused candidate all-gather, aux graph, commit metadata), which native SGLang uses too
ENV = {"SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION": "1"}

ARGS = [
    "--trust-remote-code",
    "--served-model-name",
    "kimi-k3.1",
    "--dtype",
    "bfloat16",
    "--language-only",
    "--tp-size",
    "16",
    "--dcp-size",
    "1",
    "--ep-size",
    "1",
    "--no-enable-megamoe-for-layernorm-sp",
    "--context-length",
    "1048576",
    "--max-running-requests",
    "1",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--page-size",
    "64",
    "--attention-backend",
    "dsa",
    "--dsa-prefill-backend",
    "trtllm",
    "--dsa-decode-backend",
    "trtllm",
    "--moe-runner-backend",
    "flashinfer_mxfp4",
    "--mamba-ssm-dtype",
    "float32",
    "--cuda-graph-backend-decode",
    "full",
    "--cuda-graph-bs-decode",
    "1",
    "--mem-fraction-static",
    "0.88",
    "--random-seed",
    "42",
    "--speculative-algorithm",
    "DFLASH",
    "--speculative-num-draft-tokens",
    "8",
    "--speculative-draft-kv-cache-dtype",
    "fp8_e4m3",
    "--speculative-draft-attention-backend",
    "cutedsl_mla",
    "--speculative-draft-model-quantization",
    "unquant",
    "--speculative-draft-window-size",
    "1024",
    "--mamba-radix-cache-strategy",
    "extra_buffer",
    "--enable-linear-replayssm-spec",
    "--hybrid-cache-checkpoints-level",
    "3",
] + os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_EXTRA_ARGS", "").split()
