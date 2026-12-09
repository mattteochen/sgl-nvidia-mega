# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3-Flash (NVFP4) servers the serving tests launch: GB300, TP2/TP4/TP8, MTP
(EAGLE 4 steps / topk 1 / 5 draft tokens: verify steps of 5 rows a request). The
megakernel switch is set per launch, so a test launches the baseline (SGLang's own
path) and the candidate with the same arguments."""

import os

MODEL = os.environ.get(
    "SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH", "nvidia/GLM-5.3-Flash-NVFP4"
)
# An already running server, so the same checks can score one arm launched elsewhere.
URL = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_URL")
ENV: dict[str, str] = {}
# Tokens per request of the MTP chain (--speculative-num-draft-tokens).
TOKENS = 5
# 3 requests x 5 verify tokens = 15 rows (inside moe_flash M<=16 and oneshot_ar_mhc M<=32).
# 8 requests x 5 verify tokens = 40 rows (moves across both M<=16 and M<=32 boundaries).
COVERED_REQUESTS = 3
BOUNDARY_REQUESTS = 8


def args_for_tp(
    tp_size: int, *, max_running_requests: int = BOUNDARY_REQUESTS
) -> list[str]:
    """Return the launch arguments admitted by ``glm5_next/spec.py`` for ``tp_size``."""
    return [
        "--trust-remote-code",
        "--tp",
        str(tp_size),
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--mamba-ssm-dtype",
        "float32",
        "--dsa-decode-backend",
        "trtllm",
        "--moe-runner-backend",
        "flashinfer_trtllm",
        "--speculative-algorithm",
        "EAGLE",
        "--speculative-num-steps",
        str(TOKENS - 1),
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        str(TOKENS),
        "--enable-linear-replayssm-spec",
        "--cuda-graph-max-bs-decode",
        str(max_running_requests),
        "--max-running-requests",
        str(max_running_requests),
    ] + os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_EXTRA_ARGS", "").split()


# The default TP4 launch, as docs/models/glm5_next.md launches it.
ARGS = args_for_tp(4)
