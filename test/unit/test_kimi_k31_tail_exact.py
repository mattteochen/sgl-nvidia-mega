# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 published MoE tail ``WaveMoeTailExact`` on one GPU, all TP sources local.

The tails' latent and output stores are ``multimem.st``, so the latent mailbox and the
output rows live in multicast objects (CUDA driver multicast API, no process group); on
GB300 with driver 13.1 a one-device multicast object is rejected, so a second local GPU holds
a copy that only absorbs the stores. Unused mailbox rows hold a finite, distinctive value (1024), so a read of a wrong
slot shows up in the output instead of hiding as NaN.

- The production dispatch (``MoeTailWeights``) at its WaveMoeTailExact batches, TP16 B1-8
  and TP8 B1-4 (TP8 B5-8 run WaveMoeTail): every output row against a float32 reference of the
  tail (sum of the sources, RMS norm with gamma, the shard's up projection, plus the RS
  sum), within the BF16 rounding of the terms the kernel rounds; outputs finite; no write
  outside the rank's shard; the previous parity re-armed; the latent and RS slots untouched.
- TP16 at 1-8 rows: bit for bit equal to the unfolded front ``MoeTail`` (fold=False) on the
  same mailbox contents (the front tail finalizes this rank's latent from expanded rows with
  one weight of 1, so both kernels sum the same words).
Runner requirement: two SM103 GPUs with multicast (NVLS) on one host. On GB300 with
driver 13.1 CUDA rejects a one-device multicast object (``cuMulticastCreate`` with ``numDevices = 1`` returns
INVALID_VALUE on GB300, driver 13.1), and a one-rank symmetric-memory group has no
multicast pointer. This repository's unit-test CI is CPU only, where the class skips; run
it by hand on a GB300 host (``CUDA_VISIBLE_DEVICES`` with at least two GPUs)."""

import unittest

import torch

SENTINEL = -0x80000000
UNUSED = 1024.0


def sm103():
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and torch.cuda.get_device_capability() == (10, 3)
    )


def _ok(result):
    from cuda.bindings import driver as cu

    err, *values = result
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err}")
    return values[0] if len(values) == 1 else None


class _Array:
    def __init__(self, ptr, n):
        self.__cuda_array_interface__ = {
            "shape": (n,),
            "typestr": "<i2",
            "data": (ptr, False),
            "version": 3,
        }


class LocalMulticast:
    """``nbytes`` bound to a multicast object over two local GPUs (on GB300 with driver
    13.1, ``cuMulticastCreate`` with one device returns INVALID_VALUE; other GPUs and
    drivers not checked): ``tensor`` is the BF16 unicast mapping of ``device``'s copy, ``mc`` the
    multicast address (``multimem`` stores reach both copies; the second only absorbs
    them)."""

    def __init__(self, nbytes, device):
        from cuda.bindings import driver as cu

        devices = [device.index, (device.index + 1) % torch.cuda.device_count()]
        for d in devices:
            torch.empty(1, device=torch.device("cuda", d))  # primary contexts exist
        prop = cu.CUmulticastObjectProp()
        prop.numDevices, prop.size, prop.handleTypes = len(devices), nbytes, 0
        flag = cu.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_MINIMUM
        gran = _ok(cu.cuMulticastGetGranularity(prop, flag))
        size = -(-nbytes // gran) * gran
        prop.size = size
        self.handle = _ok(cu.cuMulticastCreate(prop))
        for d in devices:
            _ok(cu.cuMulticastAddDevice(self.handle, _ok(cu.cuDeviceGet(d))))
        self.memory = []
        for d in devices:
            mem = cu.CUmemAllocationProp()
            mem.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            mem.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            mem.location.id = d
            agran = _ok(
                cu.cuMemGetAllocationGranularity(
                    mem,
                    cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            )
            self.memory.append(_ok(cu.cuMemCreate(size, mem, 0)))
            with torch.cuda.device(d):
                _ok(cu.cuMulticastBindMem(self.handle, 0, self.memory[-1], 0, size, 0))
        with torch.cuda.device(device):
            uc = self._map(self.memory[0], size, max(agran, gran), device.index)
            self.mc = self._map(self.handle, size, gran, device.index)
        self.tensor = torch.as_tensor(_Array(uc, nbytes // 2), device=device).view(
            torch.bfloat16
        )

    @staticmethod
    def _map(handle, size, align, index):
        from cuda.bindings import driver as cu

        va = _ok(cu.cuMemAddressReserve(size, align, 0, 0))
        _ok(cu.cuMemMap(va, size, 0, handle, 0))
        access = cu.CUmemAccessDesc()
        access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = index
        access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _ok(cu.cuMemSetAccess(va, size, [access], 1))
        return int(va)


def bf16_values(t):
    """BF16 values with no zero (a zero pair can form the sentinel word)."""
    t = t.to(torch.bfloat16)
    t[t == 0] = 2.0**-20
    return t


@unittest.skipUnless(
    sm103(),
    "needs two SM103 GPUs on one host (GB300, driver 13.1: one-device multicast rejected)",
)
class WaveMoeTailExactTest(unittest.TestCase):
    def setup_case(self, tp, batch, par, rearm):
        from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.tail_runtime import CAP

        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator(device=dev).manual_seed(1000 * tp + batch)
        shard = 7168 // tp
        lat_mc = LocalMulticast(3 * tp * CAP * 3584 * 2, dev)
        latent = lat_mc.tensor.view(3, tp, CAP, 3584)
        latent.fill_(UNUSED)
        rs = torch.full((3, tp, CAP, shard), UNUSED, dtype=torch.bfloat16, device=dev)
        latent[par, :, :batch] = bf16_values(
            torch.randn(tp, batch, 3584, device=dev, generator=g) * 0.1
        )
        rs[par, :, :batch] = bf16_values(
            torch.randn(tp, batch, shard, device=dev, generator=g) * 0.05
        )
        latent.view(torch.int32)[rearm] = (
            0x12345678  # the previous parity, to be re-armed
        )
        rs.view(torch.int32)[rearm] = 0x12345678
        weight = bf16_values(torch.randn(shard, 3584, device=dev, generator=g) * 0.02)
        gamma = bf16_values(1 + 0.1 * torch.randn(3584, device=dev, generator=g))
        return dev, shard, lat_mc, latent, rs, weight, gamma

    def launch(
        self,
        code,
        views,
        dev,
        latent_mc,
        latent,
        rs,
        peers,
        expanded,
        weights,
        shared,
        par,
        rearm,
        rank,
        eps,
        batch,
    ):
        from cutlass import Float32, Int32, Int64

        from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import stream, to_cute
        from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.tail_runtime import CAP, flat

        out_mc = LocalMulticast(CAP * 7168 * 2, dev)
        out_mc.tensor.view(torch.int32).fill_(SENTINEL)
        args = (flat(latent), flat(rs))
        rows = (
            flat(expanded),
            flat(weights),
            flat(shared),
            to_cute(peers, 16),
            flat(out_mc.tensor),
        )
        rows += (
            Int64(latent_mc),
            Int64(out_mc.mc),
            Int32(par),
            Int32(rank),
            Int32(CAP),
            Float32(eps),
        )
        rows += (Int32(rearm), Int32(batch))
        code(*args, *views, *rows, stream(dev))
        torch.cuda.synchronize()
        return out_mc.tensor.view(CAP, 7168)

    @staticmethod
    def production(tp, batch, weight, gamma, eps):
        """The production tail of MoE layer 1 of 4 (parity 1, re-arm 0) at ``batch``: the
        dispatch must pick WaveMoeTailExact."""
        from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.tail_runtime import (
            MoeTailWeights,
            exact,
        )

        assert exact(tp, batch), f"tp{tp} b{batch} is not a WaveMoeTailExact batch"
        tail = MoeTailWeights(tp, weight, gamma, eps, 1, 4, (batch,))
        code, views, share, twoshot = tail.codes[batch]
        assert not share and not twoshot
        return tail, code, views

    def run_case(self, tp, batch, par=1, rearm=0, rank=3, eps=1e-6):
        dev, shard, lat_mc, latent, rs, weight, gamma = self.setup_case(
            tp, batch, par, rearm
        )
        peers = torch.zeros(tp, dtype=torch.int64, device=dev)
        unused = torch.zeros(batch * 16 * 3584, dtype=torch.bfloat16, device=dev)
        _, code, views = self.production(tp, batch, weight, gamma, eps)
        rs_before = rs[par].clone()
        out = self.launch(
            code,
            views,
            dev,
            lat_mc.mc,
            latent,
            rs,
            peers,
            unused,
            unused[: batch * 16],
            unused[: batch * 7168],
            par,
            rearm,
            rank,
            eps,
            batch,
        )

        # float32 reference, rounded where the kernel rounds
        x = latent[par, :, :batch].float().sum(0)
        xb = x.to(torch.bfloat16).float()
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        y = (xb * inv * gamma.float()).to(torch.bfloat16).float()
        up = (y @ weight.float().t()).to(torch.bfloat16).float()
        rs_sum = rs[par, :, :batch].float().sum(0).to(torch.bfloat16).float()
        ref = (up + rs_sum).to(torch.bfloat16).float()
        got = out[:batch, rank * shard : (rank + 1) * shard].float()
        self.assertTrue(
            bool(torch.isfinite(got).all()), f"tp{tp} b{batch}: non-finite outputs"
        )
        # BF16 ulps (at most 2^-7 of the value) of the terms the kernel rounds after FP32
        # differences from the reference (approximate rsqrt, square-sum order): two of the up
        # projection (y can round the other way), one of the RS sum and one of the output.
        ulp = 2.0**-7
        tol = ulp * (2 * up.abs() + rs_sum.abs() + ref.abs()) + 1e-6
        bad = ~((got - ref).abs() <= tol)
        self.assertFalse(
            bool(bad.any()),
            f"tp{tp} b{batch}: {int(bad.sum())} outputs off, max err "
            f"{float((got - ref).abs().max()):.3g}",
        )
        words = out.view(torch.int32)
        written = torch.zeros_like(words, dtype=torch.bool)
        written[:batch, rank * shard // 2 : (rank + 1) * shard // 2] = True
        self.assertTrue(
            bool((words[~written] == SENTINEL).all()),
            "rows outside the rank's shard written",
        )
        self.assertTrue(
            bool((latent.view(torch.int32)[rearm, :, :batch] == SENTINEL).all()),
            "latent not re-armed",
        )
        self.assertTrue(
            bool((rs.view(torch.int32)[rearm, :, :batch] == SENTINEL).all()),
            "RS not re-armed",
        )
        self.assertTrue(
            bool((latent.view(torch.int32)[par, :, :batch] != SENTINEL).all()),
            "published slots touched",
        )
        self.assertTrue(torch.equal(rs[par], rs_before), "RS slots touched")

    def bitwise_case(self, batch, par=1, rearm=0, rank=3, eps=1e-6, tp=16):
        """WaveMoeTailExact vs the unfolded front MoeTail on the same mailbox contents."""
        dev, shard, lat_mc, latent, rs, weight, gamma = self.setup_case(
            tp, batch, par, rearm
        )
        # The front tail finalizes this rank's latent row from 16 expanded rows: row 0 with
        # weight 1, the rest 0, so it multicasts exactly the words already in the slot.
        expanded = torch.zeros(batch, 16, 3584, dtype=torch.bfloat16, device=dev)
        expanded[:, 0] = latent[par, rank, :batch]
        weights = torch.zeros(batch, 16, dtype=torch.bfloat16, device=dev)
        weights[:, 0] = 1.0
        # ... and pushes this rank's shared rows: its own shard segment lands in the local RS
        # box (peer `rank`), the other segments in scratch boxes.
        shared = bf16_values(torch.randn(batch, 7168, device=dev) * 0.05)
        rs[par, rank, :batch] = shared[:, rank * shard : (rank + 1) * shard]
        boxes = [torch.zeros_like(rs) for _ in range(tp)]
        boxes[rank] = rs
        peers = torch.tensor(
            [b.data_ptr() for b in boxes], dtype=torch.int64, device=dev
        )
        before = (latent.clone(), rs.clone())
        from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.tail_runtime import compile_tail

        tail, code, views = self.production(tp, batch, weight, gamma, eps)
        front = compile_tail(
            tp, batch, dev.index, "front", fold=False
        )  # reads the shard by TMA
        rows = (
            expanded.view(-1),
            weights.view(-1),
            shared.view(-1),
            par,
            rearm,
            rank,
            eps,
            batch,
        )
        a = self.launch(front, tail.views, dev, lat_mc.mc, latent, rs, peers, *rows)
        self.assertTrue(
            torch.equal(latent[par], before[0][par]),
            "front finalize changed the latent slot",
        )
        self.assertTrue(
            torch.equal(rs[par], before[1][par]), "front push changed the RS slot"
        )
        b = self.launch(code, views, dev, lat_mc.mc, latent, rs, peers, *rows)
        cols = slice(rank * shard, (rank + 1) * shard)
        written = a[:batch, cols].view(torch.int32)
        self.assertTrue(
            bool((written != SENTINEL).all()), "front tail left output words unwritten"
        )
        self.assertTrue(
            torch.equal(
                a[:batch, cols].view(torch.int16), b[:batch, cols].view(torch.int16)
            ),
            f"b{batch}: WaveMoeTailExact differs from the unfolded front MoeTail",
        )

    def test_tp16(self):
        for batch in range(1, 9):
            with self.subTest(batch=batch):
                self.run_case(16, batch)

    def test_tp8(self):
        for batch in range(1, 5):
            with self.subTest(batch=batch):
                self.run_case(8, batch)

    def test_tp16_bitwise_front(self):
        for batch in range(1, 9):
            with self.subTest(batch=batch):
                self.bitwise_case(batch)


if __name__ == "__main__":
    unittest.main()


try:
    from sgl_nvidia_mega.kimi_k31.sm103.k3.moe import tail_runtime
except ImportError:  # CuTe DSL not installed (CPU runner without cutlass)
    tail_runtime = None


@unittest.skipIf(
    tail_runtime is None, "needs the CuTe DSL (cutlass) to import the K3.1 MoE tail"
)
class TestTailSelection(unittest.TestCase):
    """Which tail serves each batch (CPU): WaveMoeTailExact up to TP8 B4 / TP16 B8, WaveMoeTail above."""

    def test_selection(self):
        for tp, last_exact in ((8, 4), (16, 8)):
            for batch in range(1, 17):
                exact = tail_runtime.exact(tp, batch)
                self.assertEqual(exact, batch <= last_exact, (tp, batch))
                self.assertEqual(
                    tail_runtime.wave_published(tp, batch),
                    batch > last_exact,
                    (tp, batch),
                )
                self.assertTrue(tail_runtime.published(tp, batch), (tp, batch))
                if (
                    exact
                ):  # WaveMoeTailExact's CTAs poll their slices; no shared reduced rows
                    self.assertFalse(tail_runtime.shares(tp, batch), (tp, batch))

    def test_layout_bound(self):
        # 64-row tiles of the 7168-row shard and at most 8 rows; other TP sizes keep the front tail.
        self.assertFalse(tail_runtime.exact(4, 1))
        self.assertFalse(tail_runtime.exact(32, 1))
        self.assertFalse(tail_runtime.exact(16, 9))
