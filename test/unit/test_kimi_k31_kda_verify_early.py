# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 KDA ReplaySSM verify: the early schedule (loads that do not depend on the predecessor
issued before the PDL wait) applies exactly where the token-owned prologue runs, and the early kernel
writes the same bits as the same schedule without early. The rule test needs the CuTe DSL; the
bitwise test needs an SM103 GPU."""

import unittest
from unittest import mock

import torch


def kda_verify():
    try:
        from sgl_nvidia_mega.kimi_k31.sm103.k3.kda import verify
    except ImportError as error:  # CPU runner without the CuTe DSL
        raise unittest.SkipTest(f"needs the CuTe DSL: {error}")
    return verify


def sm103():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


class EarlyScheduleRule(unittest.TestCase):
    def test_token_owned_prologue_only(self):
        early = kda_verify().early_schedule
        # TP16, one request, Q8: 8 CTAs per head, one token each -> early.
        self.assertEqual(early(1, 8, (0, 8, 2, 8)), (1, 8, 2, 8))
        # Cluster from the request count when the schedule leaves it 0 (8 for one request, else 4).
        self.assertEqual(early(1, 8, (0, 8, 2, 0)), (1, 8, 2, 0))
        self.assertEqual(early(2, 4, (0, 8, 2, 0)), (1, 8, 2, 0))
        # Tokens != CTAs per head (the replicated prologue): unchanged.
        self.assertEqual(early(1, 16, (0, 8, 1, 8)), (0, 8, 1, 8))
        self.assertEqual(
            early(2, 8, (0, 8, 2, 4)), (0, 8, 2, 4)
        )  # GB300 TP8 table entry
        self.assertEqual(early(3, 5, (0, 8, 2, 4)), (0, 8, 2, 4))
        # A schedule that already sets early is kept.
        self.assertEqual(early(1, 8, (3, 8, 2, 8)), (3, 8, 2, 8))


def _inputs(heads, q, dev):
    g = torch.Generator(device=dev).manual_seed(7)
    d = heads * 128
    r = lambda *s, sc=1.0: torch.randn(*s, device=dev, generator=g) * sc  # noqa: E731
    weights = dict(
        conv_weight=r(3 * d, 1, 4, sc=0.3).float(),
        f_b_weight=r(d, 128, sc=0.05).to(torch.bfloat16),
        a_log=r(heads, sc=0.5).float(),
        dt_bias=r(d, sc=0.5).float(),
        norm_weight=(1 + r(128, sc=0.1)).float(),
        lower_bound=-5.0,
        eps=1e-6,
    )
    pitch = 4 * d + 128 + heads
    pitch += -pitch % 8
    slots, length, rows = 4, 16, 2
    pools = dict(
        conv=r(slots, 3 * d, 3, sc=0.5).to(torch.bfloat16),
        temporal=r(slots, heads, 128, 128, sc=0.05).float(),
        conv_windows=torch.zeros(rows, 16, 3 * d, 3, dtype=torch.bfloat16, device=dev),
        rings=(
            torch.zeros(slots, heads, length, 128, dtype=torch.bfloat16, device=dev),
            torch.zeros(slots, heads, length, 128, dtype=torch.bfloat16, device=dev),
            torch.zeros(slots, heads, length, 128, dtype=torch.float32, device=dev),
            torch.zeros(slots, heads, length, dtype=torch.float32, device=dev),
        ),
    )
    projected = r(q, pitch).to(torch.bfloat16)
    slot = torch.tensor([1], dtype=torch.int32, device=dev)
    row = torch.tensor([0], dtype=torch.int32, device=dev)
    return weights, pitch, pools, projected, slot, row


@unittest.skipUnless(sm103(), "needs an SM103 GPU")
class EarlyVerifyBitwise(unittest.TestCase):
    def test_tp16_one_request_q8(self):
        from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import stream, to_cute

        verify = kda_verify()
        dev = torch.device("cuda", torch.cuda.current_device())
        heads, q = 6, 8  # TP16: 6 KDA heads per rank
        late = lambda r, qq, device, heads=None: (0, 8, 2, 8)  # noqa: E731  the same schedule without early
        outputs = []
        for schedule in (late, verify.verify_schedule):
            weights, pitch, pools, projected, slot, row = _inputs(heads, q, dev)
            out = torch.zeros(q, heads * 128, dtype=torch.bfloat16, device=dev)
            with mock.patch.object(verify, "verify_schedule", schedule):
                prov = verify.PreparedKdaVerify(
                    **weights, policies={(1, q): (pitch, 0)}, conv_dim_first=True
                )
                prov.prepare_caches(
                    (pools["conv"], pools["temporal"]),
                    conv_window=pools["conv_windows"].transpose(-1, -2),
                    rings=pools["rings"],
                )
            ops = prov._verify_operands(
                (pools["conv"], pools["temporal"]), projected, slot, out, row,
                pools["conv_windows"].transpose(-1, -2), pools["rings"],
            )  # fmt: skip
            views = tuple(to_cute(t, 16) for t in ops)
            prov.kernels[1, q](*views[:13], *prov.scalars, *views[13:], stream(dev))
            torch.cuda.synchronize()
            outputs.append(
                [t.clone() for t in ops if t.dtype in (torch.bfloat16, torch.float32)]
            )
        self.assertEqual(verify.verify_schedule(1, q, dev, heads=heads)[0], 1)
        for plain, early in zip(*outputs):
            self.assertTrue(
                torch.equal(
                    plain.view(-1).view(
                        torch.int16 if plain.dtype == torch.bfloat16 else torch.int32
                    ),
                    early.view(-1).view(
                        torch.int16 if early.dtype == torch.bfloat16 else torch.int32
                    ),
                )
            )


if __name__ == "__main__":
    unittest.main()
