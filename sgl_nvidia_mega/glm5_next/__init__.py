# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3-Flash (``Glm5NextForConditionalGeneration``) SM103 megakernel package."""

from __future__ import annotations

import os

MODEL_TYPE = "glm5_next"
ARCHITECTURE = "Glm5NextForConditionalGeneration"
DRAFT_ARCHITECTURE = "Glm5NextForConditionalGenerationNextN"


def env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable (``1/true/yes/on``)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


HIDDEN_SIZE = 4096
NUM_LAYERS = 45
FIRST_K_DENSE_REPLACE = 3
NUM_EXPERTS = 288
TOP_K = 8
HC_MULT = 4
HC_SINKHORN_ITERS = 20
SWIGLU_LIMIT = 10.0

# Pinned HF config fields that the GLM-5.3-Flash SM103 kernels are built for.
HF_CONFIG = dict(
    hidden_size=HIDDEN_SIZE,
    num_hidden_layers=NUM_LAYERS,
    first_k_dense_replace=FIRST_K_DENSE_REPLACE,
    num_attention_heads=64,
    q_lora_rank=1536,
    kv_lora_rank=512,
    qk_nope_head_dim=256,
    qk_rope_head_dim=0,
    v_head_dim=256,
    n_routed_experts=NUM_EXPERTS,
    num_experts_per_tok=TOP_K,
    n_shared_experts=1,
    n_group=1,
    topk_group=1,
    norm_topk_prob=True,
    scoring_func="sigmoid",
    topk_method="noaux_tc",
    moe_intermediate_size=2048,
    swiglu_limit=SWIGLU_LIMIT,
    mhc=True,
    hc_mult=HC_MULT,
    hc_sinkhorn_iters=HC_SINKHORN_ITERS,
    linear_num_heads=64,
    linear_head_dim=128,
    linear_conv_kernel_dim=4,
)
