# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The kernel directory this GPU runs: ``sm103/`` on SM103 (GB300), ``sm107/`` on SM107
(Rubin). The two directories do not overlap (AGENTS.md): ``sm107/`` is a copy of
``sm103/`` changed for Rubin, and neither checks for the other architecture.

``select`` is the only place that maps an architecture to a directory. Model code
imports the kernel modules from here (``from sgl_nvidia_mega.minimax_m31.kernels import
host``); each name is a stand-in that resolves to the module of the chosen directory on
first use and forwards every attribute to it. The directory is chosen once a process,
from the GPU's compute capability, or set beforehand with ``use`` (tests, tools). On a
host without CUDA (CPU tests, static checks) the names resolve to ``sm103/``.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Optional, Sequence

SM103, SM107 = (10, 3), (10, 7)
DIRECTORIES = {SM103: "sm103", SM107: "sm107"}

# name -> module path inside a kernel directory
MODULES = {
    "host": "host",
    "nvcc": "nvcc",
    "mega_attention": "attention.mega_attention",
    "token_parallel": "moe.token_parallel",
    "backbone": "draft.backbone",
    "markov": "draft.markov",
}

_chosen: Optional[str] = None


def select(sm: Sequence[int]) -> Optional[str]:
    """The kernel directory for compute capability ``sm``, or None (no kernels)."""
    return DIRECTORIES.get(tuple(int(v) for v in sm))


def use(sm: Sequence[int]) -> str:
    """Fix this process's directory to ``sm``'s before the first kernel use."""
    global _chosen
    directory = select(sm)
    if directory is None:
        raise ValueError(f"no MiniMax-M3.1 kernels for compute capability {tuple(sm)}")
    if _chosen is not None and _chosen != directory:
        raise RuntimeError(f"kernel directory already {_chosen}, not {directory}")
    _chosen = directory
    return directory


def directory() -> str:
    """This process's kernel directory, chosen on first call."""
    global _chosen
    if _chosen is None:
        import torch

        if torch.cuda.is_available():
            use(torch.cuda.get_device_capability())
        else:
            _chosen = DIRECTORIES[SM103]
    return _chosen


def module(name: str) -> ModuleType:
    """The chosen directory's module ``name`` (a key of ``MODULES``)."""
    return importlib.import_module(
        f"sgl_nvidia_mega.minimax_m31.{directory()}.{MODULES[name]}"
    )


def toolkit_floor() -> tuple[int, int]:
    """The oldest nvcc the chosen directory's MegaAttention builds with: 13.4 for
    QMUL4 on SM103, 13.5 for sm_107a on SM107."""
    nvcc = module("nvcc")
    return (
        nvcc.TOOLKIT_VERSION if hasattr(nvcc, "TOOLKIT_VERSION") else nvcc.QMUL4_VERSION
    )


class _Module:
    """A kernel module of the chosen directory, resolved on first attribute access."""

    __slots__ = ("_name",)

    def __init__(self, name: str):
        object.__setattr__(self, "_name", name)

    def __getattr__(self, attr: str):
        return getattr(module(object.__getattribute__(self, "_name")), attr)

    def __setattr__(self, attr: str, value) -> None:
        raise AttributeError(
            "set attributes on kernels.module(name), not on its stand-in"
        )

    def __repr__(self) -> str:
        return f"<kernels.{object.__getattribute__(self, '_name')}>"


host = _Module("host")
nvcc = _Module("nvcc")
mega_attention = _Module("mega_attention")
token_parallel = _Module("token_parallel")
backbone = _Module("backbone")
markov = _Module("markov")
