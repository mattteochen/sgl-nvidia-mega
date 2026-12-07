# SPDX-License-Identifier: Apache-2.0
"""The verify lm_head (``kimi_k31/verify_head.VerifyHead``): a TP16 rank's vocabulary shard
(10240 x 7168 BF16) at the verify row counts 8 and 16 (8 per request) matches
``torch.mm`` (FP32 accumulation, BF16 out) to BF16 rounding plus summation order, keeps the
shard width, and returns None for an unprepared row count, a non-contiguous or a non-BF16
input (SGLang's lm_head runs): one SM100-family GPU, skipped elsewhere. A weight it does not
take is declined with its cause (CPU)."""

import unittest

import torch


def sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


@unittest.skipUnless(sm100(), "needs an SM100-family GPU")
class VerifyHeadTest(unittest.TestCase):
    def test_matches_mm(self):
        from sgl_nvidia_mega.kimi_k31.verify_head import verify_head

        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator(device=dev).manual_seed(7)
        weight = (torch.randn(10240, 7168, device=dev, generator=g) * 0.02).to(
            torch.bfloat16
        )
        head, why = verify_head(weight, [8, 16])
        self.assertIsNotNone(head, why)
        for rows in (8, 16, 8):
            hidden = torch.randn(rows, 7168, device=dev, generator=g).to(torch.bfloat16)
            got = head(hidden)
            ref = torch.mm(hidden, weight.T)
            self.assertEqual(tuple(got.shape), (rows, 10240))
            self.assertEqual(got.dtype, torch.bfloat16)
            torch.testing.assert_close(got.float(), ref.float(), rtol=1.6e-2, atol=2e-2)
        hidden = torch.randn(24, 7168, device=dev, generator=g).to(torch.bfloat16)
        self.assertIsNone(head(hidden))
        wide = torch.randn(8, 2 * 7168, device=dev, generator=g).to(torch.bfloat16)
        self.assertIsNone(head(wide[:, ::2]))
        self.assertIsNone(head(hidden[:8].float()))


class VerifyHeadDeclines(unittest.TestCase):
    """CPU: a weight the head does not take is declined with its cause before any GPU work."""

    def test_declines_a_weight_it_does_not_take(self):
        from sgl_nvidia_mega.kimi_k31.verify_head import verify_head

        for weight in (
            torch.zeros(256, 7168),  # FP32
            torch.zeros(256, 4096, dtype=torch.bfloat16),  # not [*, 7168]
            torch.zeros(7168, dtype=torch.bfloat16),  # not a matrix
        ):
            with self.subTest(shape=tuple(weight.shape), dtype=str(weight.dtype)):
                head, why = verify_head(weight, [8])
                self.assertIsNone(head)
                self.assertIn("BF16 [*, 7168]", why)


if __name__ == "__main__":
    unittest.main()
