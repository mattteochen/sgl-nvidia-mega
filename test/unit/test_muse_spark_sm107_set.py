# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Muse Spark's two component sets: the Rubin set lives in muse_spark/sm107, the GB300 set in muse_spark/components, and
the loader registers the Rubin set only on an architecture spec.COMPONENT_ISAS lists for it."""

from __future__ import annotations

from pathlib import Path

import pytest

from sgl_nvidia_mega.muse_spark import components

MUSE_SPARK = Path(components.__file__).resolve().parents[1]


def test_rubin_set_lives_in_sm107():
    assert components.SM107 <= set(components.COMPONENTS)
    for name in components.SM107:
        assert (MUSE_SPARK / "sm107" / f"{name}.py").is_file(), name
        assert not (MUSE_SPARK / "components" / f"{name}.py").exists(), name


def test_gb300_set_stays_in_components():
    for name in set(components.COMPONENTS) - components.SM107 - components.SM103:
        assert (MUSE_SPARK / "components" / f"{name}.py").is_file(), name
        assert not (MUSE_SPARK / "sm107" / f"{name}.py").exists(), name


@pytest.mark.parametrize(
    "capability, admitted",
    [((10, 7), True), ((10, 3), False), (None, False)],
)
def test_rubin_set_registers_only_on_its_architecture(
    monkeypatch, capability, admitted
):
    pytest.importorskip("sglang")
    from sgl_nvidia_mega.muse_spark.spec import COMPONENT_ISAS

    assert COMPONENT_ISAS["sm107"] == frozenset({"sm_107"})
    monkeypatch.setattr(components, "_capability", lambda: capability)
    reason = components._sm107_refusal()
    if admitted:
        assert reason is None
    else:
        assert reason is not None and "sm_107" in reason


@pytest.mark.parametrize(
    "backend_source, reachable",
    [
        ("from fa import flash_attn_with_kvcache\n", True),
        (
            "try:\n    from fa import flash_attn_with_kvcache\nexcept ImportError:\n    flash_attn_with_kvcache = None\n",
            True,
        ),
        (
            "class B:\n    def __init__(self):\n        from fa import flash_attn_with_kvcache\n",
            False,
        ),
    ],
)
def test_draft_attn_refuses_a_backend_without_its_module_level_hook_target(
    monkeypatch, tmp_path, backend_source, reachable
):
    """draft_attn hooks the FlashAttention backend module's flash_attn_with_kvcache; a backend that binds the function
    per instance (SGLang after 306ccf6) never calls the hook, so the component refuses instead of reporting engaged."""
    import importlib.util
    import types

    from sgl_nvidia_mega.muse_spark.sm107 import draft_attn

    backend = (
        tmp_path
        / "sglang"
        / "srt"
        / "layers"
        / "attention"
        / "flashattention_backend.py"
    )
    backend.parent.mkdir(parents=True)
    backend.write_text(backend_source)
    spec = types.SimpleNamespace(submodule_search_locations=[str(tmp_path / "sglang")])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert draft_attn._target_reachable() is reachable

    records = []
    monkeypatch.setenv("MUSE_VR_DRAFT_ATTN", "1")
    monkeypatch.setattr(
        draft_attn.bed, "report", lambda name, ok, **kw: records.append((name, ok, kw))
    )
    if not reachable:
        assert draft_attn.register() is False
        assert records == [
            (
                "draft_attn",
                False,
                {"reason": f"no module-level hook target {draft_attn.TARGET}"},
            )
        ]


def _fake_sglang(monkeypatch, tmp_path, files):
    """An SGLang source tree under tmp_path with ``files`` ({relpath: source}), found by find_spec("sglang")."""
    import importlib.util
    import types

    for rel, source in files.items():
        path = tmp_path / "sglang" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    spec = types.SimpleNamespace(submodule_search_locations=[str(tmp_path / "sglang")])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)


@pytest.mark.parametrize("shared_workspace", [False, True])
def test_proj_publish_refuses_sglang_with_the_shared_symmetric_workspace(
    monkeypatch, tmp_path, shared_workspace
):
    """The publish kernels step the push plane's per-block counters; SGLang's shared symmetric workspace replaces them,
    so there the component refuses at registration."""
    from sgl_nvidia_mega.muse_spark.sm107 import proj_publish

    files = {"srt/distributed/device_communicators/custom_all_reduce_v2.py": ""}
    if shared_workspace:
        files[proj_publish.SHARED_WORKSPACE] = ""
    _fake_sglang(monkeypatch, tmp_path, files)
    assert proj_publish._push_plane_kept() is not shared_workspace

    if shared_workspace:
        records = []
        monkeypatch.setenv("MUSE_VR_PROJ_PUBLISH", "1")
        monkeypatch.setitem(proj_publish._state, "engaged", None)
        monkeypatch.setattr(
            proj_publish.bed,
            "report",
            lambda name, ok, **kw: records.append((name, ok, kw)),
        )
        assert proj_publish.register() is False
        assert records == [
            (
                "proj_publish",
                False,
                {
                    "reason": "the publish kernels are not ported to SGLang's shared symmetric workspace"
                },
            )
        ]


@pytest.mark.parametrize(
    "boundary_source, defined",
    [
        (
            "class FusedPostNormResidualPreNorm:\n    def forward_with_ag(self, stream, local, comm):\n        pass\n",
            True,
        ),
        (
            "class FusedPostNormResidualPreNorm:\n    def forward_jit(self):\n        pass\n",
            False,
        ),
    ],
)
def test_moe_tail_refuses_without_its_consumer_hook_target(
    monkeypatch, tmp_path, boundary_source, defined
):
    """moe_tail's reduce hook returns the MoE output unprojected for the boundary's forward_with_ag to finish; without
    that method the component refuses instead of registering the reduce hook alone."""
    from sgl_nvidia_mega.muse_spark.sm107 import moe_tail

    _fake_sglang(monkeypatch, tmp_path, {moe_tail.BOUNDARY_SOURCES[0]: boundary_source})
    assert moe_tail._consumer_defined() is defined

    if not defined:
        records = []
        monkeypatch.setenv("MUSE_VR_MOE_TAIL", "1")
        monkeypatch.setattr(
            moe_tail.bed,
            "report",
            lambda name, ok, **kw: records.append((name, ok, kw)),
        )
        assert moe_tail.register() is False
        assert records == [
            (
                "moe_tail",
                False,
                {"reason": f"no hook target {moe_tail.T_FORWARD_WITH_AG}"},
            )
        ]
