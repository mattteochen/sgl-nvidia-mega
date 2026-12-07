# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The verify graph's lm_head as one megakernel split-K GEMM.

SGLang's lm_head in the verify graph is a cuBLAS split-K GEMM plus its ``splitKreduce``
kernel (two launches, no PDL wait in either). This is the same product over this rank's
vocabulary shard ([shard, 7168] BF16, padded rows included, so the logits keep SGLang's
shard width) as one ``SplitKGemm`` launch with BF16 rows out. The draft head
(``sm103/draft/head.py``) runs the same lm_head shard at the same row counts (8 per request),
so this takes its tactic (``sm103/draft/tactics.py`` "head": split 1 on GB300, one CTA per 128
vocabulary rows)."""

from __future__ import annotations

import logging
from typing import Iterable, Optional

import torch

logger = logging.getLogger(__name__)


class VerifyHead:
    """``hidden [rows, 7168] BF16 -> logits [rows, shard] BF16`` for the prepared ``rows``."""

    def __init__(self, weight: torch.Tensor, rows: Iterable[int]):
        from .sm103.draft.tactics import draft_tactic
        from .sm103.k3.gemm.projection import PreparedProjection

        rows = sorted(set(int(r) for r in rows))
        tactic = draft_tactic("head", weight.device)
        self.projection = PreparedProjection(
            weight, {r: tactic for r in rows}
        ).prepare()
        self.rows = frozenset(rows)
        self.logits = torch.empty(
            rows[-1], weight.shape[0], dtype=torch.bfloat16, device=weight.device
        )
        self.calls = 0

    def __call__(self, hidden: torch.Tensor) -> Optional[torch.Tensor]:
        """The logits, or None for a shape it was not prepared for (SGLang's lm_head runs)."""
        rows = hidden.shape[0]
        if (
            rows not in self.rows
            or not hidden.is_contiguous()
            or hidden.dtype != torch.bfloat16
        ):
            return None
        logits = self.logits[:rows]
        self.projection.run(hidden, logits)
        if self.calls == 0:
            logger.info(
                "NVIDIA megakernel: verify lm_head as one split-K GEMM (%d x %d shard)",
                rows,
                logits.shape[1],
            )
        self.calls += 1
        return logits


def verify_head(
    weight: torch.Tensor, rows: Iterable[int]
) -> tuple[Optional[VerifyHead], str]:
    """The head over this rank's lm_head shard ``weight`` for the verify row counts, or None
    and why not."""
    if weight.dtype != torch.bfloat16 or weight.dim() != 2 or weight.shape[1] != 7168:
        return (
            None,
            f"lm_head weight {weight.dtype} {tuple(weight.shape)} is not BF16 [*, 7168]",
        )
    if torch.cuda.get_device_capability(weight.device)[0] != 10:
        return None, "not an SM100-family GPU"
    return VerifyHead(weight, rows), "active"
