# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 shared down GEMM with the RS push in its epilogue (``SplitKPushGemm`` and its
persistent form ``PersistentPushGemm`` via ``PreparedProjection.run_push``): the output rows
equal ``run``'s bit for bit, and every peer's RS slot (parity, rank) holds the rows' shard as
``WaveMoeTail.push_kernel`` stores it (row ``token``, shard ``column // (7168 / tp)``, -0 made
+0). The peers are local buffers here (one GPU). Needs an SM103 GPU. ``TestPersistentCtas`` (CPU) checks when the persistent
form is chosen."""

import unittest

import torch


def sm103():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


@unittest.skipUnless(sm103(), "needs an SM103 GPU")
class SharedDownPush(unittest.TestCase):
    def run_case(self, tp, batch, parity=1, rank=3, capacity=64, sms=None):
        import cutlass

        from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import to_cute
        from sgl_nvidia_mega.kimi_k31.sm103.k3.common.policy import batch_table
        from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm.projection import PreparedProjection
        from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.front import SHARED_TACTICS

        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator(device=dev).manual_seed(tp * 100 + batch)
        width = 6144 // tp
        tactic = batch_table(SHARED_TACTICS[width][1])[batch]
        weight = (torch.randn(7168, width, device=dev, generator=g) * 0.05).to(
            torch.bfloat16
        )
        h = torch.randn(batch, width, device=dev, generator=g).to(torch.bfloat16)
        h[0, :8] = 0  # rows with exact zeros (signed zeros in the products)
        down = PreparedProjection(weight, {batch: tactic}).prepare()
        self.assertTrue(down.pushable(batch))
        ref = torch.empty(batch, 7168, dtype=torch.bfloat16, device=dev)
        down.run(h, ref)
        shard = 7168 // tp
        boxes = [
            torch.full((2 * tp * capacity * shard,), -1, dtype=torch.int16, device=dev)
            for _ in range(tp)
        ]
        peers = torch.tensor(
            [b.data_ptr() for b in boxes], dtype=torch.int64, device=dev
        )
        out = torch.empty_like(ref)
        code = down.push_kernel(batch, tp, sms)
        down.run_push(
            code,
            h,
            out,
            to_cute(peers),
            cutlass.Int32(parity),
            cutlass.Int32(rank),
            cutlass.Int32(capacity),
        )
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(out.view(torch.int16), ref.view(torch.int16)),
            "rows differ from run",
        )
        bits = ref.view(torch.int16).clone()
        bits[bits == -32768] = 0  # -0 -> +0
        for j, box in enumerate(boxes):
            slot = box.view(2, tp, capacity, shard)[parity, rank, :batch]
            self.assertTrue(
                torch.equal(slot, bits[:, j * shard : (j + 1) * shard]),
                f"peer {j} slot",
            )
            others = box.view(2, tp, capacity, shard).clone()
            others[parity, rank, :batch] = -1
            self.assertTrue(
                bool((others == -1).all()), f"peer {j}: stores outside the slot"
            )

    def test_tp16(self):
        for batch in range(1, 9):
            with self.subTest(batch=batch):
                self.run_case(16, batch)

    def test_tp16_persistent(self):
        """The down tiles on fewer persistent CTAs (the SMs left beside the experts):
        same rows and slots, including CTAs with unequal tile counts."""
        for sms in (1, 3, 8, 55):
            for batch in (1, 8):
                with self.subTest(sms=sms, batch=batch):
                    self.run_case(16, batch, sms=sms)

    def test_tp8(self):
        for batch in range(1, 9):
            with self.subTest(batch=batch):
                self.run_case(8, batch)


try:
    from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm.projection import PreparedProjection
except ImportError:  # CuTe DSL not installed (CPU runner without cutlass)
    PreparedProjection = None


@unittest.skipIf(
    PreparedProjection is None, "needs the CuTe DSL (cutlass) to import the projection"
)
class TestPersistentCtas(unittest.TestCase):
    """When the down GEMM goes persistent (CPU): only with fewer free SMs than output tiles."""

    def ctas(self, rows, tile, sms):
        from types import SimpleNamespace

        down = SimpleNamespace(
            weight=SimpleNamespace(shape=(rows, 384)), policies={8: (tile, 8, 1, 3)}
        )
        return PreparedProjection.persistent_ctas(down, 8, sms)

    def test_rule(self):
        # TP16 shared down: 7168 rows in 128-row tiles = 56 tiles.
        self.assertEqual(self.ctas(7168, 128, 8), 8)  # beside the 144-CTA experts grid
        self.assertEqual(self.ctas(7168, 128, 1), 1)
        self.assertEqual(self.ctas(7168, 128, 55), 55)
        self.assertEqual(self.ctas(7168, 128, 56), 0)  # one CTA per tile: no waves
        self.assertEqual(self.ctas(7168, 128, 152), 0)
        self.assertEqual(self.ctas(7168, 128, 0), 0)
        self.assertEqual(self.ctas(7168, 128, None), 0)  # not beside the experts
        self.assertEqual(self.ctas(7100, 128, 55), 55)  # partial last tile still counts


if __name__ == "__main__":
    unittest.main()
