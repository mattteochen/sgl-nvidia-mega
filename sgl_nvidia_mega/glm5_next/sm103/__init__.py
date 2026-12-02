# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SM103 kernels for GLM-5.3-Flash: persistent NVFP4 MoE, fused 1-shot sentinel AR + mHC,
cluster-split KDA verify/decode, and dual-half NextN EH RMSNorm."""

from __future__ import annotations

__all__ = ["VALIDATED_CUTLASS_DSL", "cutlass_supported"]

# CuTe DSL versions the SM103 kernels were validated on.
VALIDATED_CUTLASS_DSL: tuple[str, ...] = ("4.8.0",)


def cutlass_supported() -> tuple[bool, str]:
    """(ok, reason): False when cutlass is missing or not a validated version."""
    try:
        import cutlass
    except Exception as e:  # noqa: BLE001
        return False, f"cutlass-dsl not importable ({type(e).__name__})"
    ver = str(getattr(cutlass, "__version__", ""))
    if ver not in VALIDATED_CUTLASS_DSL:
        validated = ", ".join(VALIDATED_CUTLASS_DSL)
        return False, (
            f"cutlass-dsl {ver or '<unknown>'} not validated (validated: {validated})"
        )
    return True, ""
