# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MiniMax-M3.1 on Rubin (SM107), on CPU: both specs admit SM107 next to SM103, one
place maps an architecture to a kernel directory, ``sm107/`` and ``sm103/`` do not
overlap, ``sm107/`` builds without QMUL4 (with the toolkit that accepts sm_107a), and
the FP16 sequence that stands in for QMUL4 there is exact before its one rounding."""

from pathlib import Path

import pytest
import torch

from sgl_nvidia_mega.minimax_m31 import draft, kernels, spec

PACKAGE = Path(kernels.__file__).parent
RING_MATH = "attention/kernel/mega_attention/include/sm100/common/ring_math.cuh"
QMUL4_PTX = "mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4"


@pytest.fixture
def chosen(monkeypatch):
    """A clean per-test kernel directory choice."""
    monkeypatch.setattr(kernels, "_chosen", None)
    return kernels


@pytest.mark.parametrize("which", [spec, draft])
def test_the_specs_admit_sm103_and_sm107(which):
    assert which.SPEC.requires.isas == frozenset({"sm_103", "sm_107"})


@pytest.mark.parametrize(
    "sm, directory",
    [((10, 3), "sm103"), ((10, 7), "sm107"), ((10, 0), None), ((9, 0), None)],
)
def test_one_place_maps_an_architecture_to_a_directory(sm, directory):
    assert kernels.select(sm) == directory


def test_the_directory_is_chosen_once(chosen):
    assert chosen.use((10, 7)) == "sm107"
    assert chosen.use((10, 7)) == "sm107"
    with pytest.raises(RuntimeError):
        chosen.use((10, 3))
    with pytest.raises(ValueError):
        kernels.use((9, 0))


def test_the_stand_ins_forward_to_the_chosen_directory(chosen):
    chosen.use((10, 7))
    assert chosen.nvcc.TOOLKIT_VERSION == (13, 5)
    assert chosen.module("nvcc").__name__ == "sgl_nvidia_mega.minimax_m31.sm107.nvcc"
    with pytest.raises(AttributeError):
        chosen.nvcc.TOOLKIT_VERSION = (13, 4)


@pytest.mark.parametrize("sm, floor", [((10, 3), (13, 4)), ((10, 7), (13, 5))])
def test_the_toolkit_floor_is_the_directorys(chosen, sm, floor):
    chosen.use(sm)
    assert chosen.toolkit_floor() == floor


def _sources(directory):
    root = PACKAGE / directory
    return [
        p for p in root.rglob("*") if p.suffix in {".py", ".cu", ".cuh", ".hpp", ".h"}
    ]


@pytest.mark.parametrize("directory, other", [("sm103", "sm107"), ("sm107", "sm103")])
def test_the_architecture_directories_do_not_overlap(directory, other):
    for path in _sources(directory):
        assert f"minimax_m31.{other}" not in path.read_text(), path


def test_the_model_code_imports_kernels_through_one_place():
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel.startswith(("sm103/", "sm107/")):
            continue
        text = path.read_text()
        assert "minimax_m31.sm103" not in text and "minimax_m31.sm107" not in text, rel


def test_sm107_builds_without_qmul4_and_sm103_keeps_it():
    assert QMUL4_PTX not in (PACKAGE / "sm107" / RING_MATH).read_text()
    assert QMUL4_PTX in (PACKAGE / "sm103" / RING_MATH).read_text()
    for path in _sources("sm107"):
        assert QMUL4_PTX not in path.read_text(), path


def test_sm107s_capability_gates_name_sm107_only():
    assert (
        "SUPPORTED_CAPABILITIES = ((10, 7),)"
        in (PACKAGE / "sm107" / "draft/markov.py").read_text()
    )


def _e2m1_values():
    # the 16 E2M1 codes: sign, 2-bit exponent, 1-bit mantissa
    mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    return torch.tensor(mags + [-m for m in mags], dtype=torch.float32)


def _e4m3_values():
    # every finite E4M3 (float8_e4m3fn) value
    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    return codes[torch.isfinite(codes)]


def test_the_fp16_stand_in_for_qmul4_is_exact_before_its_one_rounding():
    """Every E2M1 x E4M3 product is exact in FP16 (as in FP32), so rounding it once to
    E4M3 (RN, satfinite) gives what QMUL4's single rounding of the exact product gives."""
    a, s = torch.meshgrid(_e2m1_values(), _e4m3_values(), indexing="ij")
    exact = a * s
    fp16 = (a.half() * s.half()).float()
    assert torch.equal(fp16, exact)
    assert exact.abs().max() <= 6 * 448
