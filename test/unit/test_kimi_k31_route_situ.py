# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 RouteSitu (moe/front.py): the route and copy polls fail-stop on the build
deadline, and the routing kernel publishes no re-arm fence.

The static cases run on the CPU runner. ``RoutePollGPU`` runs ``front.poll`` on one
SM100+ GPU: a deadline of D seconds waits for any publish earlier than D and
fail-stops only after D; deadline 0 never checks. Each GPU case runs in its own
process (a fail-stop poisons the CUDA context)."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONT = ROOT / "sgl_nvidia_mega/kimi_k31/sm103/k3/moe/front.py"


def _tree() -> ast.Module:
    return ast.parse(FRONT.read_text())


def _definition(*qualname: str) -> ast.AST:
    body: list[ast.stmt] = _tree().body
    node: ast.AST | None = None
    for name in qualname:
        node = next(
            item
            for item in body
            if isinstance(item, (ast.ClassDef, ast.FunctionDef)) and item.name == name
        )
        body = node.body
    assert node is not None
    return node


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    def called(func: ast.expr) -> str | None:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
        return None

    return [
        item
        for item in ast.walk(node)
        if isinstance(item, ast.Call) and called(item.func) == name
    ]


def _mentions(node: ast.AST, name: str) -> bool:
    return any(
        isinstance(item, ast.Name) and item.id == name for item in ast.walk(node)
    )


class RouteDeadlineStatic(unittest.TestCase):
    def test_poll_fail_stops_on_a_sampled_timer(self):
        poll = _definition("poll")
        self.assertEqual(len(_calls(poll, "fail_stop")), 1)
        self.assertEqual(len(_calls(poll, "global_timer_ns")), 1)
        self.assertTrue(_mentions(poll, "DEADLINE_POLL_INTERVAL"))

    def test_route_and_copy_poll_with_the_kernel_deadline(self):
        for method in ("route", "copy"):
            calls = _calls(_definition("RouteSitu", method), "poll")
            self.assertTrue(calls, method)
            for call in calls:
                self.assertIn("self.deadline_ns", ast.unparse(call), method)

    def test_shared_front_forwards_the_build_deadline_to_both_route_kernels(self):
        init = _definition("SharedFront", "__init__")
        calls = _calls(init, "compile_route")
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertTrue(_mentions(call, "deadline_ns"), ast.unparse(call))

    def test_routing_kernel_publishes_no_rearm_fence(self):
        # A slot's next remote writer is the next MoE layer's front GEMM, which starts
        # only after this grid completes (griddepcontrol.wait chain).
        route_situ = _definition("RouteSitu")
        for fence in ("rearm_fence", "rearm_fence_end", "fence_acq_rel_gpu"):
            self.assertEqual(_calls(route_situ, fence), [], fence)


CASE = textwrap.dedent(
    """
    import sys, time
    import torch, cutlass
    import cutlass.cute as cute
    from cutlass import Int64, Uint32
    from cutlass.cute.runtime import make_fake_stream
    from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import stream
    from sgl_nvidia_mega.kimi_k31.sm103.k3.common.primitives import launch
    from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.front import poll

    class PollOne:
        def __init__(self, deadline_ns):
            self.deadline_ns = deadline_ns

        @cute.jit
        def __call__(self, *args):
            launch(self.kernel, args, 1, 32)

        @cute.kernel
        def kernel(self, args):
            box_a, out_a = args[0:2]
            gmem = cute.AddressSpace.gmem
            box = cute.make_tensor(
                cute.make_ptr(cutlass.BFloat16, box_a, gmem, assumed_align=16),
                cute.make_layout(8),
            )
            out = cute.make_tensor(
                cute.make_ptr(Uint32, out_a, gmem, assumed_align=16), cute.make_layout(4)
            )
            tid, _, _ = cute.arch.thread_idx()
            if tid == 0:
                got = poll(box.iterator, 0, 1, self.deadline_ns)
                for k in cutlass.range_constexpr(4):
                    out[k] = got[0, k]

    deadline_ns, delay_s = int(sys.argv[1]), float(sys.argv[2])
    dev = torch.device("cuda", 0)
    box = torch.full((4,), -(2**31), dtype=torch.int32, device=dev)  # the -0.0 sentinel
    out = torch.zeros(4, dtype=torch.int32, device=dev)
    row = torch.tensor([1, 2, 3, 4], dtype=torch.int32).pin_memory()
    code = cute.compile(PollOne(deadline_ns), Int64(0), Int64(0), make_fake_stream())
    torch.cuda.synchronize()
    poller, writer = torch.cuda.Stream(dev), torch.cuda.Stream(dev)
    t0 = time.time()
    with torch.cuda.stream(poller):
        code(Int64(box.data_ptr()), Int64(out.data_ptr()), stream(dev))
    time.sleep(delay_s)
    with torch.cuda.stream(writer):
        box.copy_(row, non_blocking=True)
    try:
        poller.synchronize()
        ok = out.tolist() == [1, 2, 3, 4]
        print(f"RESULT done ok={ok} after {time.time() - t0:.3f}s")
    except Exception as e:
        print(f"RESULT failed after {time.time() - t0:.3f}s: {str(e).splitlines()[0][:80]}")
    """
)


def _run_case(deadline_ns: int, delay_s: float) -> str:
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="0")
    with tempfile.TemporaryDirectory() as tmp:
        # CuTe compiles a kernel from its source file: the case runs from a file.
        script = Path(tmp) / "route_poll_case.py"
        script.write_text(CASE)
        r = subprocess.run(
            [sys.executable, str(script), str(deadline_ns), str(delay_s)],
            capture_output=True,
            text=True,
            timeout=180,
            env=env,
        )
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("RESULT")]
    return (
        lines[-1] if lines else f"RESULT crashed rc={r.returncode}: {r.stderr[-200:]}"
    )


def _blackwell() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@unittest.skipUnless(_blackwell(), "needs an SM100+ GPU")
class RoutePollGPU(unittest.TestCase):
    def test_a_publish_before_the_deadline_is_waited_for(self):
        for delay in (0.2, 2.0):
            got = _run_case(10 * 10**9, delay)
            self.assertIn(
                "done ok=True", got, f"deadline 10 s, publish after {delay} s"
            )

    def test_the_deadline_fail_stops_after_it_expires(self):
        got = _run_case(1 * 10**9, 3.0)
        # fail_stop poisons the context: the next CUDA call reports the illegal address
        self.assertTrue(
            "failed" in got
            or "ILLEGAL_ADDRESS" in got
            or "illegal memory access" in got,
            f"deadline 1 s, publish after 3 s: {got}",
        )

    def test_deadline_0_never_checks(self):
        got = _run_case(0, 1.0)
        self.assertIn("done ok=True", got, f"deadline 0, publish after 1 s: {got}")


if __name__ == "__main__":
    unittest.main()
