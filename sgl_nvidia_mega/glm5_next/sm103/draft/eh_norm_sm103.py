# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Python wrapper for SM103 dual-half parallel Fused EH RMSNorm (H=4096 BF16)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from sgl_nvidia_mega.glm5_next.sm103 import load_sm103_cpp_extension

_THIS_DIR = Path(__file__).resolve().parent
_EXT = None
_DEFAULT_HALF_WARPS = 4


def _load_extension(arch_override: Optional[str] = None):
    global _EXT
    if _EXT is not None:
        return _EXT
    _EXT = load_sm103_cpp_extension(
        name="eh_norm_sm103_ext",
        build_subdir="eh_norm_sm103",
        sources=[str(_THIS_DIR / "eh_norm_sm103.cu")],
        arch_override=arch_override,
    )
    return _EXT


def prepare_eh_norm_sm103(device: Optional[torch.device] = None) -> None:
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    with torch.cuda.device(dev):
        _load_extension()


def eh_norm_sm103_supported(
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
) -> bool:
    return (
        inputs_embeds.is_cuda
        and inputs_embeds.dtype == torch.bfloat16
        and previous_hidden.dtype == torch.bfloat16
        and enorm_weight.dtype == torch.bfloat16
        and hnorm_weight.dtype == torch.bfloat16
        and inputs_embeds.dim() == 2
        and inputs_embeds.shape[1] == 4096
        and previous_hidden.shape == inputs_embeds.shape
        and inputs_embeds.stride(1) == 1
        and previous_hidden.stride(1) == 1
    )


def fused_eh_norm_sm103(
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    *,
    output: Optional[torch.Tensor] = None,
    half_warps: Optional[int] = None,
) -> torch.Tensor:
    if output is None:
        output = torch.empty(
            (inputs_embeds.shape[0], 8192),
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )
    if inputs_embeds.shape[0] == 0:
        return output
    ext = _load_extension()
    hw = _DEFAULT_HALF_WARPS if half_warps is None else int(half_warps)
    ext.eh_norm_sm103_run(
        inputs_embeds,
        previous_hidden,
        enorm_weight,
        hnorm_weight,
        output,
        float(eps),
        hw,
    )
    return output
