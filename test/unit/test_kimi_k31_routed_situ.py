# SPDX-License-Identifier: Apache-2.0
"""The routed experts' SiTU (``kimi_k31/sm103/k3/moe/math.routed_situ``: launch-time FP32
reciprocals of beta and linear beta, no input clamps) against the previous form (``routed_situ_runtime``: per-element
``rcp.approx`` of the parameters, inputs clamped to +-FLT_MAX), on one GPU, elementwise.

Tolerance fixed before the run (a numerics change): for finite inputs the two agree within 4 FP32 ulp
of the larger magnitude (the reciprocal of 25 may differ by one ulp between ``rcp.approx`` and the rounded 1/25; the
operation sequence is the same); NaN stays NaN and +-inf inputs give the same value. The count of bitwise-different
outputs is printed.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="Requires SM100/SM103",
)

BETA, LINEAR_BETA = 4.0, 25.0


def _device(gate: torch.Tensor, up: torch.Tensor):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.math import (
        routed_situ,
        routed_situ_runtime,
    )

    @cute.kernel
    def kernel(
        g: cute.Tensor,
        u: cute.Tensor,
        new: cute.Tensor,
        old: cute.Tensor,
        n: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * 256 + tid
        if i < n:
            beta, lb = cutlass.Float32(BETA), cutlass.Float32(LINEAR_BETA)
            new[i] = routed_situ(
                g[i],
                u[i],
                beta,
                lb,
                cutlass.Float32(1 / BETA),
                cutlass.Float32(1 / LINEAR_BETA),
            )
            old[i] = routed_situ_runtime(g[i], u[i], beta, lb, cutlass.Float32(0))

    @cute.jit
    def run(
        g: cute.Tensor,
        u: cute.Tensor,
        new: cute.Tensor,
        old: cute.Tensor,
        n: cutlass.Int32,
    ):
        kernel(g, u, new, old, n).launch(
            grid=[(n + 255) // 256, 1, 1], block=[256, 1, 1]
        )

    n = gate.numel()
    new = torch.empty(n, dtype=torch.float32, device="cuda")
    old = torch.empty(n, dtype=torch.float32, device="cuda")
    run(from_dlpack(gate), from_dlpack(up), from_dlpack(new), from_dlpack(old), n)
    torch.cuda.synchronize()
    return new, old


def test_routed_situ_matches_the_runtime_reciprocal_form():
    g = torch.Generator(device="cuda").manual_seed(0)
    gate = torch.randn(1 << 20, device="cuda", generator=g) * 8
    up = torch.randn(1 << 20, device="cuda", generator=g) * 40
    edges = torch.tensor(
        [
            0.0,
            -0.0,
            1e-38,
            -1e-38,
            1e-45,
            3.4e38,
            -3.4e38,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        device="cuda",
    )
    gate = torch.cat([gate, edges, edges.flip(0)]).contiguous()
    up = torch.cat([up, edges.flip(0), edges]).contiguous()
    new, old = _device(gate, up)
    differ = (new.view(torch.int32) != old.view(torch.int32)) & ~(
        new.isnan() & old.isnan()
    )
    print(f"bitwise-different outputs: {int(differ.sum())} of {new.numel()}")
    assert torch.equal(new.isnan(), old.isnan())
    finite = new.isfinite() & old.isfinite()
    assert torch.equal(new[~finite & ~new.isnan()], old[~finite & ~old.isnan()])
    scale = torch.maximum(new[finite].abs(), old[finite].abs()).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    ulp = scale * 2.0**-23
    assert ((new[finite] - old[finite]).abs() <= 4 * ulp).all()
