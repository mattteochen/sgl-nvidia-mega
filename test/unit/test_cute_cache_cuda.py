# SPDX-License-Identifier: Apache-2.0
"""The megakernel CuTe compile cache across processes on a GB300 (skipped elsewhere):
a first process compiles and exports, a second loads every kernel from disk and
the loaded plan kernel writes the same bytes."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="needs an sm_103 GPU (the K3.1 kernels compiled here)",
)

CHILD = textwrap.dedent(
    """
    import hashlib, json, sys
    import torch
    from sgl_nvidia_mega.common import cute_cache
    from sgl_nvidia_mega.kimi_k31.sm103.draft.chain import compile_conv, compile_norm
    from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import stream
    from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.experts import PLAN_BYTES
    from sgl_nvidia_mega.kimi_k31.sm103.k3.moe.experts_runtime import compile_plan, tensor

    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a"
    compile_norm(arch)
    compile_conv(arch)
    plan_kernel = compile_plan(8, 0, False)
    cute_cache.finish_build("the test")
    torch.manual_seed(0)
    x = torch.randn(8, 3584, device="cuda", dtype=torch.bfloat16)
    plan = torch.zeros(PLAN_BYTES, device="cuda", dtype=torch.uint8)
    plan_kernel(tensor(x), tensor(plan), stream(torch.device("cuda", 0)))
    torch.cuda.synchronize()
    print(json.dumps({"stats": dict(cute_cache.STATS),
                      "plan": hashlib.sha256(plan.cpu().numpy().tobytes()).hexdigest()}))
    """
)


def _run(cache_dir):
    env = dict(os.environ, CUTE_DSL_CACHE_DIR=str(cache_dir), CUDA_VISIBLE_DEVICES="0")
    out = subprocess.run(
        [sys.executable, "-c", CHILD],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def test_second_process_loads_what_the_first_compiled(tmp_path):
    first = _run(tmp_path)
    second = _run(tmp_path)
    assert first["stats"].get("miss", 0) >= 3
    assert second["stats"].get("hit", 0) >= 3 and second["stats"].get("miss", 0) == 0
    assert first["plan"] == second["plan"]
