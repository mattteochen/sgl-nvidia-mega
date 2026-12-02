# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Low-latency small-M GEMM planning for GLM-5.3-Flash (H=4096) on GB300 SM103."""

from __future__ import annotations

from sgl_nvidia_mega.glm5_next.ll import gemm_plan

__all__ = ["gemm_plan", "tolerances"]


def tolerances() -> dict[str, float]:
    """Named numerical tolerances for GLM-5.3-Flash low-latency GEMM kernels."""
    return dict(gemm_plan.TOLERANCES)
