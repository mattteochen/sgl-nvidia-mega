# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Weight layout verification and compact FC2 record packing for GLM-5.3-Flash
(H=4096, E=288, inter in {256 (TP8), 512 (TP4), 1024 (TP2)}).

Reads processed TRT-LLM NVFP4 FC1 weights in place (zero extra FC1 memory!) and
packs FC2 into 1-chunk-per-unit records [E][quarters][4 CTAs][2 * 18432 B].
"""

from __future__ import annotations

import torch

from .constants import HIDDEN

FC1_BYTES = HIDDEN // 2  # 2048 packed E2M1 bytes per FC1 row
FC1_SF = HIDDEN // 16  # 256 E4M3 scales per FC1 row
SLOT = 18432  # 16 KiB weights (4 tiles x 4 KiB) + 2 KiB scales (4 tiles x 512 B)
FC2_SLOTS = 2  # 8 tiles per CTA (K_CTA = 1024 = 8 * 128) = EXACTLY 1 BIG chunk!
FC2_RECORD = FC2_SLOTS * SLOT  # 36,864 B per (expert, quarter, CTA)


class LayoutMismatch(RuntimeError):
    """Processed TRT-LLM weights do not match the expected layout."""


def fc1_sources(inter: int, device=None) -> torch.Tensor:
    """[2 * inter] source row of each processed FC1 row, indexing cat([gate, up])."""
    r = torch.arange(2 * inter)
    i = r % 32
    h = 64 * (r // 128) + 16 * ((r // 32) % 4) + 2 * (i & 7) + (i >> 4)
    return torch.where((i & 8) != 0, h, inter + h).to(device)


def fc2_sources(device=None) -> torch.Tensor:
    """[4096] source row of each processed FC2 row."""
    r = torch.arange(HIDDEN)
    p = r % 32
    return ((r // 32) * 32 + 4 * (p & 7) + (p >> 3)).to(device)


def interleave_offsets(rows: int, cols: int, device=None) -> torch.Tensor:
    """[rows, cols] byte offset of each scale in the 128 x 4 TRT-LLM interleave."""
    r = torch.arange(rows).view(rows, 1)
    c = torch.arange(cols).view(1, cols)
    off = (
        ((r // 128) * (cols // 4) + c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + c % 4
    )
    return off.to(device)


def interleave(sf: torch.Tensor) -> torch.Tensor:
    rows, cols = sf.shape[-2:]
    off = interleave_offsets(rows, cols, sf.device).flatten()
    out = torch.empty(*sf.shape[:-2], rows * cols, dtype=torch.uint8, device=sf.device)
    out[..., off] = sf.reshape(*sf.shape[:-2], rows * cols)
    return out


def deinterleave(flat: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    off = interleave_offsets(rows, cols, flat.device).flatten()
    return flat[..., off].reshape(*flat.shape[:-1], rows, cols)


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def expected_processed(gate, up, gate_sf, up_sf, w2, w2_sf, inter: int):
    """Expected processed TRT-LLM tensors from source-layout uint8 inputs:
    gate/up [E, inter, 2048], gate_sf/up_sf [E, inter, 256],
    w2 [E, 4096, inter/2], w2_sf [E, 4096, inter/16]."""
    src1 = fc1_sources(inter, gate.device)
    src2 = fc2_sources(w2.device)
    w13 = torch.cat([gate, up], dim=1)[:, src1].contiguous()
    s13 = interleave(torch.cat([gate_sf, up_sf], dim=1)[:, src1]).contiguous()
    w2p = w2[:, src2].contiguous()
    s2p = interleave(w2_sf[:, src2]).contiguous()
    return w13, s13, w2p, s2p


def layout_self_test(
    process, device, inter: int, experts: int = 3, seed: int = 1000
) -> int:
    """Verify server TRT-LLM weight processing matches expected layout byte for byte."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape):
        return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8).to(device)

    src = (
        rand(experts, inter, FC1_BYTES),
        rand(experts, inter, FC1_BYTES),
        rand(experts, inter, FC1_SF),
        rand(experts, inter, FC1_SF),
        rand(experts, HIDDEN, inter // 2),
        rand(experts, HIDDEN, inter // 16),
    )
    want = expected_processed(*src, inter=inter)
    got = process(*[t.clone() for t in src])
    names = ("w13", "w13 scales", "w2", "w2 scales")
    count = 0
    for name, w, t in zip(names, want, got):
        t = _u8(t).reshape(experts, -1)
        w = w.reshape(experts, -1)
        if t.shape != w.shape or not torch.equal(t, w):
            raise LayoutMismatch(
                f"processed {name} mismatch (got {tuple(t.shape)} vs {tuple(w.shape)})"
            )
        count += w.numel()
    return count


def fc2_records(
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    inter: int,
    chunk: int = 32,
) -> torch.Tensor:
    """Compact FC2 records [E][quarters][4 CTAs][2 * 18,432 B] from processed w2
    (uint8 [E, 4096, inter/2]) and processed scales ([E, 4096 * inter/16] bytes).
    """
    if inter % 64 != 0:
        raise ValueError(f"inter must be a multiple of 64, got {inter}")
    quarters = inter // 64
    fc2_bytes = inter // 2
    fc2_sf = inter // 16
    experts = w2.shape[0]
    w2 = _u8(w2).reshape(experts, HIDDEN, fc2_bytes)
    sf = _u8(w2_sf).reshape(experts, HIDDEN * fc2_sf)
    inv2 = torch.argsort(fc2_sources(w2.device))
    out = torch.empty(
        experts, quarters, 4, FC2_RECORD, dtype=torch.uint8, device=w2.device
    )
    for e0 in range(0, experts, chunk):
        ne = min(chunk, experts - e0)
        # raw: [ne, 4096 = 4 c * 8 tiles * 16 rg * 8 rr, fc2_bytes = q * 2 kh * 16 B]
        raw = w2[e0 : e0 + ne][:, inv2]
        a2 = (
            raw.view(ne, 4, 8, 16, 8, quarters, 2, 16)
            .permute(0, 5, 1, 2, 3, 6, 4, 7)
            .reshape(ne, quarters, 4, FC2_SLOTS, 4 * 4096)
        )
        # rs: [ne, 4096 = 4 c * 8 tiles * 4 q * 32 l, fc2_sf = quarters * 4 kb]
        rs = deinterleave(sf[e0 : e0 + ne], HIDDEN, fc2_sf)[:, inv2]
        s2 = (
            rs.view(ne, 4, 8, 4, 32, quarters, 4)
            .permute(0, 5, 1, 2, 4, 3, 6)
            .reshape(ne, quarters, 4, FC2_SLOTS, 4 * 512)
        )
        out[e0 : e0 + ne] = torch.cat([a2, s2], dim=-1).reshape(
            ne, quarters, 4, FC2_RECORD
        )
    return out
