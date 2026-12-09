# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 split-K projection with the late, fenced release of its dependents (``late_release``,
the KDA in-projection): only the PDL trigger moves, so the rows equal the plain kernel's bit for bit.
Needs an SM103 GPU."""

import unittest

import torch


def sm103():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


@unittest.skipUnless(sm103(), "needs an SM103 GPU")
class ProjectionLateRelease(unittest.TestCase):
    def test_kda_projection_rows(self):
        from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm.projection import (
            PreparedProjection,
            projection_tactic,
        )

        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator(device=dev).manual_seed(0)
        weight = (torch.randn(3208, 7168, device=dev, generator=g) * 0.02).to(
            torch.bfloat16
        )
        for rows in (8, 16):
            x = torch.randn(rows, 7168, device=dev, generator=g).to(torch.bfloat16)
            outs = []
            for late in (False, True):
                tactic = {rows: projection_tactic("kda", rows, dev, rows=3208)}
                proj = PreparedProjection(weight, tactic, late_release=late).prepare()
                out = torch.empty(rows, 3208, dtype=torch.bfloat16, device=dev)
                proj.run(x, out)
                torch.cuda.synchronize()
                outs.append(out)
            self.assertTrue(
                torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16)),
                f"{rows} rows",
            )


if __name__ == "__main__":
    unittest.main()
