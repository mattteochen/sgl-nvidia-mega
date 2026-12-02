# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SM103 cluster-split KDA verify and decode kernels for GLM-5.3-Flash."""

from .kda_cluster_integration import (
    KdaClusterVerifyRouter,
    attach_to_glm5_next_layer,
    glm53_kda_cluster_fast_math,
    glm53_kda_cluster_verify_enabled,
    glm53_kda_verify_fused_onorm_enabled,
)
from .verify import (
    SUPPORTED_GLM53_HEADS,
    PreparedGlmKdaDecode,
    PreparedGlmKdaVerify,
    decode_conv_weight,
    select_decode_schedule,
    select_verify_schedule,
)


def __getattr__(name: str):
    if name == "KdaClusterSplit":
        from .kernel import KdaClusterSplit

        return KdaClusterSplit
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "KdaClusterSplit",
    "KdaClusterVerifyRouter",
    "PreparedGlmKdaDecode",
    "PreparedGlmKdaVerify",
    "SUPPORTED_GLM53_HEADS",
    "attach_to_glm5_next_layer",
    "decode_conv_weight",
    "glm53_kda_cluster_fast_math",
    "glm53_kda_cluster_verify_enabled",
    "glm53_kda_verify_fused_onorm_enabled",
    "select_decode_schedule",
    "select_verify_schedule",
]
