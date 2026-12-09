# SPDX-License-Identifier: Apache-2.0
"""The next layer's attention weights brought into L2 ahead of their reads.

The verify step reads each layer's in-projection (~44 MB per rank at TP16 for KDA, ~39 MB
for MLA), its core weights and its o-proj from HBM with evict-first loads. The MoE
stream between two layers (experts, tail) also loads evict-first, and evict-first lines
take only a few MB of each L2 domain (knowledge/arch/hardware/REFERENCE.md), so lines
brought in ahead of time can stay until the next layer reads them. ``NextLayerPrefetch``
launches ``sm103/k3/common/prefetch.L2Prefetch`` (bulk L2 prefetches of a persistent
(address, bytes) table, consumption order: in-projection, core weights, o-proj) on its
own stream, forked from the main stream at one point of the layer and joined before the
step returns.

Where, how much and how wide is a plan: ``point`` (``experts``: after the MoE experts
are enqueued, the K3 base's placement; ``projection``: right after the layer's own
in-projection; ``experts-inkernel``: no side stream, each experts CTA's producer lane
prefetches its share after its last weight load, as the reference image's
``K31_PUB8_AHEAD``), the byte cap (consumption order) and the grid. The served plan
(``product_plan``): the experts prefetch
``INKERNEL_BYTES`` of the next layer's attention weights in-kernel (the mechanism of the reference
image's c1 recipe ``K31_PUB8_AHEAD``, vLLM f4c96184 ``runtime/prefetch.py:73-78``); ``off``: none.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch

POINTS = ("experts", "projection", "experts-inkernel")


@dataclass(frozen=True)
class PrefetchPlan:
    point: str
    byte_cap: int  # 0: every range
    grid: int

    @property
    def in_kernel(self) -> bool:
        return self.point == "experts-inkernel"


# How much of the next layer's attention weights (consumption order) the experts prefetch in-kernel. A tuned size,
# not an applicability condition: what pays is what the experts' drain (HBM idle after their last weight stage)
# brings into L2 before the next layer reads it; larger prefetches still in flight delay the MoE tail's first loads
# (the reference's note, vLLM f4c96184 runtime/prefetch.py:64-70); 32 MiB measured no better than 16. Capped by the
# next layer's weights themselves (range_plan stops at their end).
INKERNEL_BYTES = 16 << 20


def product_plan() -> PrefetchPlan:
    """The plan: the experts prefetch the next layer's attention weights in-kernel. It applies
    wherever the routed experts run ``ExpertsKernel`` (every batch and TP; the producer issues the prefetch after its
    last weight stage on every path); the small-batch chain's experts have no such path."""
    return PrefetchPlan("experts-inkernel", INKERNEL_BYTES, 0)


def range_plan(weights, byte_cap: int = 0):
    """(address, bytes) ranges of the weights' storage in consumption order, 16-byte aligned, without overlap,
    up to ``byte_cap`` bytes (0: all). The weights themselves are retained by the caller."""
    ranges, remaining = [], byte_cap
    for weight in weights:
        if not weight.numel():
            continue
        span = 1 + sum((n - 1) * s for n, s in zip(weight.shape, weight.stride()))
        first = weight.data_ptr()
        last = first + span * weight.element_size()
        first, last = (first + 15) // 16 * 16, last // 16 * 16
        segments = [(first, last)] if last > first else []
        for address, size in ranges:  # drop what an earlier range covers
            stop, uncovered = address + size, []
            for a, b in segments:
                if stop <= a or address >= b:
                    uncovered.append((a, b))
                else:
                    if a < address:
                        uncovered.append((a, address))
                    if stop < b:
                        uncovered.append((stop, b))
            segments = uncovered
        for a, b in segments:
            size = b - a if not byte_cap else min(b - a, remaining)
            if size:
                ranges.append((a, size))
                if byte_cap:
                    remaining -= size
            if byte_cap and remaining == 0:
                return tuple(ranges)
    return tuple(ranges)


def attention_weights(prepared, layer) -> tuple:
    """The next layer's attention weights as its kernels read them, in order: the packed in-projection, the core's
    weights (MLA: q_b, W_UK^T, W_UV; KDA: f_b), the o-proj."""
    weights = (prepared.projection_weight,)
    if prepared.kind == "mla":
        weights += tuple(prepared.core.weights[2:5])
    else:
        weights += (layer.self_attn.f_b_proj.weight,)
    return (*weights, layer.self_attn.o_proj.weight)


class NextLayerPrefetch:
    """One prefetch table per layer that has a next layer (its attention weights), launched on a side stream at
    the plan's point and joined before the step returns."""

    def __init__(self, plan: PrefetchPlan, attention: dict, layers, *, device):
        from ..sm103.k3.common.host import to_cute
        from ..sm103.k3.common.prefetch import compile_kernel

        self.plan, self.device = plan, torch.device(device)
        self.tables, self.views, self.owners = {}, {}, []
        self.bytes = {}
        layers = tuple(layers)
        import cuda.bindings.driver as cuda

        self.forked = {}
        with torch.cuda.device(self.device):
            self.stream = torch.cuda.Stream(device=self.device)
            self.launch_stream = cuda.CUstream(self.stream.cuda_stream)
            self.done = torch.cuda.Event()
            for current, following in zip(layers, layers[1:]):
                weights = attention_weights(
                    attention[int(following.layer_idx)], following
                )
                ranges = range_plan(weights, plan.byte_cap)
                if not ranges:
                    continue
                layer_id = int(current.layer_idx)
                table = torch.tensor(ranges, dtype=torch.int64, device=self.device)
                self.owners.append(weights)
                self.tables[layer_id] = table
                self.views[layer_id] = (
                    compile_kernel(len(ranges), plan.grid, None, self.device.index),
                    to_cute(table, 16),
                )
                self.bytes[layer_id] = sum(size for _, size in ranges)
                self.forked[layer_id] = torch.cuda.Event()
                # Recorded once: the build's resource inventory requires initialized events.
                self.forked[layer_id].record(torch.cuda.current_stream(self.device))
            self.done.record(self.stream)
        self.pending = False

    def fork(self, point: str, layer_id: int, rows: Optional[int] = None) -> bool:
        """At ``point`` of layer ``layer_id``: start the next layer's prefetch when the plan places it there."""
        del rows  # the plan is per build, not per row count
        if (
            point == "next_attention"
        ):  # PreparedMoE's name for its fork after the experts
            point = "experts"
        if point != self.plan.point or layer_id not in self.views:
            return False
        forked = self.forked[layer_id]
        forked.record(torch.cuda.current_stream(self.device))
        self.stream.wait_event(forked)
        code, view = self.views[layer_id]
        code(view, self.launch_stream)
        self.pending = True
        return True

    def join(self) -> None:
        """Before the step returns: the main stream waits for the side stream's last prefetch."""
        if self.pending:
            self.done.record(self.stream)
            torch.cuda.current_stream(self.device).wait_event(self.done)
            self.pending = False


def fill_ahead(table: torch.Tensor, weights, byte_cap: int) -> int:
    """The experts kernel's in-kernel prefetch table ([0] = rows, then (address, bytes) rows) for ``weights`` in
    consumption order up to ``byte_cap``; rows past the table's room are dropped with a warning. Returns the bytes
    covered."""
    planned = range_plan(weights, byte_cap)
    room = (table.numel() - 1) // 2
    if len(planned) > room:
        logging.getLogger(__name__).warning(
            "K3.1 next-layer weight prefetch: %d ranges for a %d-row table; the last %d not prefetched",
            len(planned),
            room,
            len(planned) - room,
        )
    rows = planned[:room]
    values = [len(rows)] + [v for row in rows for v in row]
    table.zero_()
    table[: len(values)].copy_(torch.tensor(values, dtype=torch.int64))
    return sum(size for _, size in rows)
