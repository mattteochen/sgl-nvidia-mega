# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Calibrated GB300 (SM103, 152 SM) small-M BF16 GEMM dispatch plan for GLM-5.3-Flash
(hidden_size=4096) across TP2, TP4, and TP8.

Covers dense and LM-head BF16 projections where SM103 CuTe DSL TGV tactics beat cuBLAS
at low token counts, and explicitly routes shapes back to cuBLAS at row counts where
cuBLAS wins (for example ``kda_o_proj`` at M >= 17 on TP4 and TP8).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

SPLITK = "splitk"
TGV = "tgv"
CUBLAS = "cublas"

# The GPU the plan was calibrated on: (compute capability, SMs).
MEASURED_DEVICE = ((10, 3), 152)
# Largest row count any range serves.
MAX_M = 64
# 8 GPCs on GB300 (SM103); a split-K cluster fits one wave within SMs - (split_k - 1) * GPCS.
GPCS = 8
SPLITK_CTA_K = 128

ROLE_DTYPES: Dict[str, str] = {
    "kda_qkvbfg": "bfloat16",
    "kda_o_proj": "bfloat16",
    "mla_q_b": "bfloat16",
    "shared_gate_up": "bfloat16",
    "eh_proj": "bfloat16",
    "lm_head": "bfloat16",
    "router": "float32",
}
ROLES = tuple(ROLE_DTYPES)


@dataclass(frozen=True)
class Range:
    """Rows [m_lo, m_hi] of a role's weight shape and the kernel serving them."""

    m_lo: int
    m_hi: int
    kernel: str  # TGV, SPLITK, or CUBLAS
    # TGV: (tactic_id,) or () for default ladder; SPLITK: (mma_m, mma_n, split_k, ab_stages).
    tactic: Tuple[int, ...] = ()


@dataclass(frozen=True)
class Entry:
    """A role's calibrated ranges at one per-rank weight shape (N, K)."""

    role: str
    shape: Tuple[int, int]
    ranges: Tuple[Range, ...]
    preferred: bool = True


def _tgv(m_lo: int, m_hi: int, tactic: Optional[int] = None) -> Range:
    return Range(
        m_lo=m_lo,
        m_hi=m_hi,
        kernel=TGV,
        tactic=(tactic,) if tactic is not None else (),
    )


def _cublas(m_lo: int, m_hi: int) -> Range:
    return Range(m_lo=m_lo, m_hi=m_hi, kernel=CUBLAS)


def _sk(m_lo: int, m_hi: int, *tactic: int) -> Range:
    return Range(m_lo=m_lo, m_hi=m_hi, kernel=SPLITK, tactic=tactic)


# GLM-5.3-Flash per-rank BF16 shapes (hidden_size=4096) calibrated on GB300 (SM103, 152 SMs).
PLAN: Tuple[Entry, ...] = (
    # TP2 KDA fused QKV + b/f/g projection (12576 x 4096)
    Entry(
        "kda_qkvbfg",
        (12576, 4096),
        (_tgv(1, 3, 11), _tgv(4, 16, 12), _tgv(17, 32, 26)),
    ),
    # TP8 KDA fused QKV + b/f/g projection (3336 x 4096)
    Entry(
        "kda_qkvbfg",
        (3336, 4096),
        (_tgv(17, 32, 21),),
    ),
    # TP2 LM head shard (77440 x 4096)
    Entry(
        "lm_head",
        (77440, 4096),
        (_tgv(1, 16, 12), _tgv(17, 32, 21)),
    ),
    # TP4 LM head shard (38720 x 4096)
    Entry(
        "lm_head",
        (38720, 4096),
        (_tgv(1, 32, 1),),
    ),
    # TP2 shared expert gate_up projection (2048 x 4096)
    Entry(
        "shared_gate_up",
        (2048, 4096),
        (_tgv(1, 16, 21),),
    ),
    # TP8 shared expert gate_up projection (512 x 4096)
    Entry(
        "shared_gate_up",
        (512, 4096),
        (_tgv(1, 32, 18),),
    ),
    # TP4 KDA o_proj and row-parallel eh_proj shard (4096 x 2048):
    # TGV tactic 21 wins for M <= 16; force cuBLAS for M >= 17.
    Entry(
        "kda_o_proj",
        (4096, 2048),
        (_tgv(1, 16, 21), _cublas(17, 64)),
    ),
    # TP8 KDA / MLA o_proj (4096 x 1024):
    # TGV tactics 2 (M <= 6) and 16 (7 <= M <= 16) beat cuBLAS; cuBLAS wins for M >= 17.
    Entry(
        "kda_o_proj",
        (4096, 1024),
        (_tgv(1, 6, 2), _tgv(7, 16, 16), _cublas(17, 64)),
    ),
    # TP8 MLA q_b projection (2048 x 1536)
    Entry(
        "mla_q_b",
        (2048, 1536),
        (_tgv(1, 16, 5), _tgv(17, 32, 18)),
    ),
    # TP2 row-parallel eh_proj shard (4096 x 4096)
    Entry(
        "eh_proj",
        (4096, 4096),
        (_tgv(1, 16),),
    ),
    # Replicated eh_proj (4096 x 8192, kept replicated on TP8)
    Entry(
        "eh_proj",
        (4096, 8192),
        (_tgv(17, 32, 21),),
    ),
    # Router logits (288 x 4096, FP32): Split-K option above tiny-router threshold.
    Entry(
        "router",
        (288, 4096),
        (_sk(17, 48, 64, 8, 4, 12),),
        preferred=False,
    ),
)

# Shape-indexed view for fast TGV dispatch overrides in SGLang BF16 GEMM paths.
TGV_SHAPE_INDEX: Dict[Tuple[int, int], Tuple[Range, ...]] = {
    e.shape: e.ranges for e in PLAN if e.preferred
}

# Named numerical tolerances against cuBLAS on the same GPU and inputs.
TOLERANCES: Dict[str, float] = {
    "ll.gemm.bf16.rel": 6e-4,
    "ll.gemm.router.rel": 5e-6,
}


def entry(
    role: str, shape: Tuple[int, int], plan: Tuple[Entry, ...] = PLAN
) -> Optional[Entry]:
    """Return the plan entry for ``role`` at per-rank weight ``shape``, or None."""
    target = tuple(shape)
    for e in plan:
        if e.role == role and e.shape == target:
            return e
    return None


def range_at(e: Entry, m: int) -> Optional[Range]:
    """Return the active Range in ``e`` covering row count ``m``, or None."""
    for r in e.ranges:
        if r.m_lo <= m <= min(r.m_hi, MAX_M):
            return r
    return None


def tgv_decision(m: int, n: int, k: int) -> Optional[bool]:
    """Return True (use TGV), False (force cuBLAS), or None (default dispatch)."""
    if m <= 0 or k % 8 != 0:
        return False
    ranges = TGV_SHAPE_INDEX.get((n, k))
    if ranges is None:
        return None
    for r in ranges:
        if r.m_lo <= m <= r.m_hi:
            if r.kernel == TGV:
                return True
            if r.kernel == CUBLAS:
                return False
    return None


def tgv_tactic(m: int, n: int, k: int) -> Optional[int]:
    """Return calibrated SM103 TGV tactic ID for ``(m, n, k)``, or None for default ladder."""
    ranges = TGV_SHAPE_INDEX.get((n, k))
    if ranges is None:
        return None
    for r in ranges:
        if r.m_lo <= m <= r.m_hi and r.kernel == TGV:
            return r.tactic[0] if r.tactic else None
    return None


def splitk_ctas(tactic: Tuple[int, ...], m: int, n: int) -> int:
    """CTAs of a split-K grid: mma_m tiles N, mma_n tiles M, split_k per tile."""
    mma_m, mma_n, split_k, _ = tactic
    return -(-n // mma_m) * -(-m // mma_n) * split_k


def splitk_fits_one_wave(
    tactic: Tuple[int, ...], m: int, n: int, sms: int, gpcs: int = GPCS
) -> bool:
    return splitk_ctas(tactic, m, n) <= sms - (tactic[2] - 1) * gpcs


def kernel_name(r: Range) -> str:
    if r.kernel == TGV:
        return f"{TGV}({r.tactic[0]})" if r.tactic else TGV
    if r.kernel == CUBLAS:
        return CUBLAS
    mma_m, mma_n, split_k, stages = r.tactic
    return f"{mma_m}x{mma_n}/k{split_k}/s{stages}"


def m_ranges(ms) -> str:
    """Format sorted row counts as compact ranges, e.g. (1, 2, 3, 5) -> '1-3,5'."""
    ms = sorted(ms)
    if not ms:
        return ""
    out, start, prev = [], ms[0], ms[0]
    for m in ms[1:]:
        if m != prev + 1:
            out.append((start, prev))
            start = m
        prev = m
    out.append((start, prev))
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)
