# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 AuxMixture (the DFlash capture layer's FP32 aux mixture, one cluster-7 launch): the aux
row it writes equals, bit for bit, the previous two-kernel version (score + combine,
kimi_k31_aux_mixture_reference.py) for 1-8 saved blocks, and it writes nothing outside its aux slot.
Needs an SM103 GPU."""

import os
import sys
import unittest

import torch


def sm103():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


@unittest.skipUnless(sm103(), "needs an SM103 GPU")
class AuxMixtureBitwise(unittest.TestCase):
    def test_against_two_kernel_reference(self):
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_fake_stream

        from sgl_nvidia_mega.kimi_k31.sm103.k3.attn_res import prepared
        from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import (
            architecture,
            dynamic_view,
            stream,
            to_cute,
        )

        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import kimi_k31_aux_mixture_reference as reference

        dev = torch.device("cuda", torch.cuda.current_device())
        arch = architecture(dev)
        g = torch.Generator(device=dev).manual_seed(5)
        r = lambda *s, sc=1.0: (torch.randn(*s, device=dev, generator=g) * sc).to(
            torch.bfloat16
        )  # noqa: E731
        rows, hidden = 8, 7168
        eps = (cutlass.Float32(1e-6), cutlass.Float32(1e-6))
        for nb in range(1, 9):
            prefix, blocks = r(rows, hidden), r(rows, nb, hidden)
            norm, query, out_norm = (
                1 + r(hidden, sc=0.1),
                r(hidden, sc=0.05),
                1 + r(hidden, sc=0.1),
            )
            source = r(rows, hidden)
            view = torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev)
            wide = torch.zeros(
                rows, 3 * hidden, dtype=torch.bfloat16, device=dev
            )  # aux rows, slot 1 written
            aux = wide[:, hidden : 2 * hidden]
            expected = torch.zeros(rows, hidden, dtype=torch.bfloat16, device=dev)
            fused = prepared.compile_aux_mixture(nb, 0, 0, arch)
            two_kernel = cute.compile(
                reference.AuxMixture(nb), *prepared._consumer_args(0, 0, True), make_fake_stream(),
                options=f"--gpu-arch={arch}",
            )  # fmt: skip

            def views(out):
                weights = (to_cute(w) for w in (norm, query, out_norm))
                return (dynamic_view(source), dynamic_view(prefix), dynamic_view(blocks), *weights,
                        dynamic_view(view), *eps, dynamic_view(out), stream(dev))  # fmt: skip

            aux.copy_(
                prefix
            )  # the consumer stores the updated prefix row into the aux row
            fused(*views(aux))
            two_kernel(*views(expected))
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(aux.view(torch.int16), expected.view(torch.int16)),
                f"nb {nb}",
            )
            self.assertFalse(wide[:, :hidden].any(), f"nb {nb}: wrote before its slot")
            self.assertFalse(
                wide[:, 2 * hidden :].any(), f"nb {nb}: wrote after its slot"
            )


if __name__ == "__main__":
    unittest.main()
