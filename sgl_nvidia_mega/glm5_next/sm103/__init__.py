# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SM103 kernels for GLM-5.3-Flash: persistent NVFP4 MoE, fused 1-shot sentinel AR + mHC,
cluster-split KDA verify/decode, calibrated BF16 TGV GEMM plan, and dual-half NextN EH RMSNorm."""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Sequence

import torch

from sgl_nvidia_mega.common.jit import cache_dir

__all__ = [
    "VALIDATED_CUTLASS_DSL",
    "cutlass_supported",
    "load_sm103_cpp_extension",
]

# CuTe DSL versions the SM103 kernels were validated on.
VALIDATED_CUTLASS_DSL: tuple[str, ...] = ("4.8.0",)
_BUILD_ENV_DEFAULTS: tuple[tuple[str, str], ...] = (
    ("MAX_JOBS", "8"),
    ("CMAKE_BUILD_PARALLEL_LEVEL", "8"),
)


def cutlass_supported() -> tuple[bool, str]:
    """(ok, reason): False when cutlass is missing or not a validated version."""
    try:
        import cutlass
    except ImportError as e:
        return False, f"cutlass-dsl not importable ({type(e).__name__})"
    ver = str(getattr(cutlass, "__version__", ""))
    if ver not in VALIDATED_CUTLASS_DSL:
        validated = ", ".join(VALIDATED_CUTLASS_DSL)
        return False, (
            f"cutlass-dsl {ver or '<unknown>'} not validated (validated: {validated})"
        )
    return True, ""


def _resolve_arch(arch_override: Optional[str] = None) -> tuple[str, str]:
    if arch_override is not None:
        arch = arch_override
    elif torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    else:
        arch = "sm_103a"
    return arch, arch.replace("sm_", "compute_")


@contextmanager
def _scoped_build_env():
    """Set default parallel-build variables only for the duration of a JIT compile."""
    previous = {key: os.environ.get(key) for key, _ in _BUILD_ENV_DEFAULTS}
    try:
        for key, value in _BUILD_ENV_DEFAULTS:
            if previous[key] is None:
                os.environ[key] = value
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def load_sm103_cpp_extension(
    *,
    name: str,
    build_subdir: str,
    sources: Sequence[str],
    extra_include_paths: Optional[Sequence[str]] = None,
    extra_cuda_cflags: Optional[Sequence[str]] = None,
    arch_override: Optional[str] = None,
):
    """Compile (with flock and scoped build env) and load an SM103 CUDA extension."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"glm5_next: extension {name} must be compiled outside CUDA-graph capture"
        )
    from torch.utils.cpp_extension import load as _load_cpp_ext

    arch, compute = _resolve_arch(arch_override)
    base = os.environ.get("TORCH_EXTENSIONS_DIR") or str(cache_dir() / "ext_cache")
    build_dir = str(Path(base) / f"{build_subdir}_{arch}")
    Path(build_dir).mkdir(parents=True, exist_ok=True)

    cuda_flags = [
        "-O3",
        "-std=c++20",
        f"-gencode=arch={compute},code={arch}",
        *(extra_cuda_cflags or ()),
        "--diag-suppress=39,161,174,177,186,940",
    ]
    load_kwargs = dict(
        name=name,
        sources=list(sources),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=cuda_flags,
        build_directory=build_dir,
        verbose=False,
    )
    if extra_include_paths is not None:
        load_kwargs["extra_include_paths"] = list(extra_include_paths)

    lock_path = Path(build_dir) / ".build.lock"
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            with _scoped_build_env():
                return _load_cpp_ext(**load_kwargs)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
