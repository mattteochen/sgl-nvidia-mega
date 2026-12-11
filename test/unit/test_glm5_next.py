# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU unit tests for the GLM-5.3-Flash SM103 megakernel spec, draft, and planners."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from sglang.kernels.plugin_kernels.nvidia import spec as registry
from sglang.srt.kernel_plugins.nvidia import binding as guards
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
from sglang.srt.server_args import ServerArgs

from sgl_nvidia_mega import plugin
from sgl_nvidia_mega.glm5_next import (
    ARCHITECTURE,
    DRAFT_ARCHITECTURE,
    HF_CONFIG,
    MODEL_TYPE,
    SWIGLU_LIMIT,
    draft,
    runtime,
    sm103,
    spec,
)
from sgl_nvidia_mega.glm5_next.runtime import hooks as runtime_hooks
from sgl_nvidia_mega.glm5_next.sm103 import gemm_plan
from sgl_nvidia_mega.glm5_next.sm103.kda import (
    kda_cluster_integration as kda_integration,
)
from sgl_nvidia_mega.glm5_next.sm103.kda import verify as kda_verify
from sgl_nvidia_mega.glm5_next.sm103.mhc import api as mhc_api
from sgl_nvidia_mega.glm5_next.sm103.moe import constants as moe_constants
from sgl_nvidia_mega.glm5_next.sm103.moe import mega_moe_flash_runtime as moe_runtime

_ISOLATED_ENVS = (
    plugin.PARITY_SORT_ENV,
    runtime.SLOTS_ENV,
    *runtime.EAGER_TEST_SWITCHES,
)


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTRY", {})
    runtime_hooks.reset_runtime_state()
    moe_runtime.clear_prepared_moe_layers()
    # setenv before delenv guarantees monkeypatch records and restores any unset
    # variable even if code under test mutates os.environ directly.
    for env_name in _ISOLATED_ENVS:
        monkeypatch.setenv(env_name, "")
        monkeypatch.delenv(env_name, raising=False)
    plugin.register()


DOCUMENTED_TP8 = dict(
    model_path="dummy",
    enable_nvidia_megakernel=True,
    tp_size=8,
    nnodes=2,
    kv_cache_dtype="fp8_e4m3",
    mamba_ssm_dtype="float32",
    moe_runner_backend="flashinfer_trtllm",
    dsa_decode_backend="trtllm",
    speculative_algorithm="EAGLE",
    speculative_num_steps=4,
    speculative_eagle_topk=1,
    speculative_num_draft_tokens=5,
    enable_linear_replayssm_spec=True,
    cuda_graph_config=default_cuda_graph_config(),
)


def _refusal(text=None, dtype="bfloat16", isa="sm_103", **args) -> str:
    hf_config = SimpleNamespace(
        architectures=[ARCHITECTURE],
        model_type=MODEL_TYPE,
        text_config=SimpleNamespace(**{**HF_CONFIG, **(text or {})}),
    )
    with (
        patch.object(guards, "plugin_reasons", return_value=[]),
        patch.object(guards, "device_isa", return_value=isa),
        patch.object(guards, "model_config_of") as model_config,
        patch.object(spec, "toolchain_reasons", return_value=[]),
    ):
        model_config.return_value = SimpleNamespace(hf_config=hf_config, dtype=dtype)
        try:
            guards.handle_nvidia_megakernel(ServerArgs(**{**DOCUMENTED_TP8, **args}))
        except ValueError as exc:
            return str(exc)
    return ""


def test_plugin_registers_target_and_draft_specs():
    for arch in (ARCHITECTURE, DRAFT_ARCHITECTURE):
        found, why = registry.find_spec(architectures=[arch], isa="sm_103")
        assert found is not None, (arch, why)


@pytest.mark.parametrize("tp_size,nnodes", [(2, 1), (4, 1), (8, 2)])
def test_documented_tp_topologies_are_accepted(tp_size, nnodes):
    assert _refusal(tp_size=tp_size, nnodes=nnodes) == ""


@pytest.mark.parametrize("tp_size", [1, 16])
def test_unsupported_tp_sizes_are_refused(tp_size):
    msg = _refusal(tp_size=tp_size, nnodes=1)
    assert msg != ""


@pytest.mark.parametrize("isa", ["sm_100", "sm_107"])
def test_unsupported_isas_are_refused(isa):
    msg = _refusal(isa=isa)
    assert msg != ""


def test_wrong_swiglu_limit_is_refused():
    msg = _refusal(text={"swiglu_limit": 7.0})
    assert "swiglu_limit" in msg, msg


def test_wrong_kv_cache_dtype_is_refused():
    msg = _refusal(kv_cache_dtype="auto")
    assert "kv_cache_dtype" in msg, msg


def test_wrong_mamba_ssm_dtype_is_refused():
    msg = _refusal(mamba_ssm_dtype="bfloat16")
    assert "mamba_ssm_dtype" in msg, msg


@pytest.mark.parametrize(
    "env_name",
    ("SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE", "SGLANG_GLM_NEXTN_MOE_PTPC"),
)
def test_draft_quant_envs_refuse_target_and_draft(monkeypatch, env_name):
    from sglang.srt.environ import envs

    monkeypatch.setattr(getattr(envs, env_name), "get", lambda: True)
    msg = _refusal()
    assert env_name in msg, msg

    hf_config = SimpleNamespace(
        model_type=MODEL_TYPE, text_config=SimpleNamespace(**HF_CONFIG)
    )
    draft_reasons = draft.SPEC.config_disable_reasons(SimpleNamespace(), hf_config)
    assert any(env_name in r for r in draft_reasons)


def test_disabled_cuda_graphs_refused_unless_parity_switch(monkeypatch):
    hf_config = SimpleNamespace(
        model_type=MODEL_TYPE, text_config=SimpleNamespace(**HF_CONFIG)
    )
    with patch.object(spec, "toolchain_reasons", return_value=[]):
        cfg_disabled = SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend="disabled")
            ),
            disable_cuda_graph=True,
            disable_decode_cuda_graph=True,
        )
        reasons = spec.SPEC.config_disable_reasons(cfg_disabled, hf_config)
        assert any("decode CUDA graphs are disabled" in r for r in reasons)
        assert any("disable_cuda_graph" in r for r in reasons)
        assert any("disable_decode_cuda_graph" in r for r in reasons)
        assert spec.decode_graph_backends() == frozenset({"full"})

        monkeypatch.setenv("SGLANG_NVIDIA_MEGAKERNEL_PARITY", "1")
        assert spec.SPEC.config_disable_reasons(cfg_disabled, hf_config) == []
        assert spec.decode_graph_backends() == frozenset({"full", "disabled"})


def test_unknown_slot_is_refused(monkeypatch):
    monkeypatch.setenv(runtime.SLOTS_ENV, "moe_flash,nonexistent_slot")
    msg = _refusal()
    assert "nonexistent_slot" in msg, msg


def test_empty_slots_disables_target_and_draft(monkeypatch):
    monkeypatch.setenv(runtime.SLOTS_ENV, "")
    assert runtime.active_slots() == frozenset()
    assert runtime.slot_reasons() == []

    ctx = SimpleNamespace(widths=(5, 10), deadline_s=30.0)
    built = runtime.build(SimpleNamespace(), ctx)
    assert built.slots == frozenset()
    assert "no slot active" in built.summary()
    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    assert built.plan(torch.zeros((5,), dtype=torch.int64), fb) is None

    built_draft = draft.SPEC.build(SimpleNamespace(), SimpleNamespace(), ctx)
    assert built_draft.active is False
    assert built_draft.widths == ()
    assert "slot draft off" in built_draft.summary()


def test_target_model_disable_reasons_checks_swiglu_limit():
    good_layer = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(
                moe_runner_config=SimpleNamespace(gemm1_clamp_limit=SWIGLU_LIMIT)
            )
        )
    )
    bad_layer = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(
                moe_runner_config=SimpleNamespace(gemm1_clamp_limit=7.0)
            )
        )
    )
    missing_rc_layer = SimpleNamespace(
        mlp=SimpleNamespace(experts=SimpleNamespace(moe_runner_config=None))
    )
    missing_limit_layer = SimpleNamespace(
        mlp=SimpleNamespace(
            experts=SimpleNamespace(
                moe_runner_config=SimpleNamespace(
                    gemm1_clamp_limit=None, swiglu_limit=None
                )
            )
        )
    )
    assert runtime.model_disable_reasons(SimpleNamespace(layers=[good_layer])) == []
    reasons = runtime.model_disable_reasons(SimpleNamespace(layers=[bad_layer]))
    assert len(reasons) == 1 and "swiglu_limit" in reasons[0]

    rc_reasons = runtime.model_disable_reasons(
        SimpleNamespace(layers=[missing_rc_layer])
    )
    assert len(rc_reasons) == 1 and "moe_runner_config" in rc_reasons[0]

    lim_reasons = runtime.model_disable_reasons(
        SimpleNamespace(layers=[missing_limit_layer])
    )
    assert len(lim_reasons) == 1 and "swiglu_limit" in lim_reasons[0]


@pytest.mark.parametrize(
    "rc",
    [
        None,
        SimpleNamespace(is_gated=True, activation="silu", gemm1_clamp_limit=None),
        SimpleNamespace(is_gated=True, activation="silu", swiglu_limit=None),
        SimpleNamespace(is_gated=True, activation="silu", gemm1_clamp_limit=0.0),
        SimpleNamespace(is_gated=True, activation="silu", gemm1_clamp_limit=7.0),
    ],
)
def test_prepare_nvfp4_moe_layer_refuses_missing_or_wrong_swiglu_limit(rc):
    layer = SimpleNamespace(moe_runner_config=rc)
    with pytest.raises(ValueError):
        moe_runtime.prepare_nvfp4_moe_layer(layer, SimpleNamespace())


def test_draft_model_disable_reasons_enforces_pure_bf16():
    bf16_w = torch.empty((4, 4), dtype=torch.bfloat16)
    good_model = SimpleNamespace(
        model=SimpleNamespace(
            eh_proj=SimpleNamespace(weight=bf16_w),
            layers=[
                SimpleNamespace(
                    mlp=SimpleNamespace(
                        gate_up_proj=SimpleNamespace(weight=bf16_w),
                        down_proj=SimpleNamespace(weight=bf16_w),
                        experts=SimpleNamespace(
                            w13_weight=bf16_w,
                            w2_weight=bf16_w,
                            w13_weight_scale=None,
                            w2_weight_scale=None,
                        ),
                    )
                )
            ],
        ),
        lm_head=SimpleNamespace(weight=bf16_w),
    )
    hf_config = SimpleNamespace(
        model_type=MODEL_TYPE, text_config=SimpleNamespace(**HF_CONFIG)
    )
    assert draft.SPEC.model_disable_reasons(good_model, hf_config) == []

    bad_w = torch.empty((4, 4), dtype=torch.float8_e4m3fn)
    bad_model = SimpleNamespace(
        model=SimpleNamespace(
            eh_proj=SimpleNamespace(weight=bad_w),
            layers=[
                SimpleNamespace(
                    mlp=SimpleNamespace(
                        gate_up_proj=SimpleNamespace(weight=bad_w),
                        down_proj=SimpleNamespace(weight=bad_w),
                        experts=SimpleNamespace(
                            w13_weight=bf16_w,
                            w2_weight=bf16_w,
                            w13_weight_scale=torch.ones(1),
                            w2_weight_scale=torch.ones(1),
                        ),
                    )
                )
            ],
        ),
        lm_head=SimpleNamespace(weight=bad_w),
    )
    reasons = draft.SPEC.model_disable_reasons(bad_model, hf_config)
    assert any("eh_proj.weight" in r for r in reasons)
    assert any("gate_up_proj.weight" in r for r in reasons)
    assert any("down_proj.weight" in r for r in reasons)
    assert any("w13_weight_scale" in r for r in reasons)
    assert any("w2_weight_scale" in r for r in reasons)

    bad_target_lm = SimpleNamespace(
        model=SimpleNamespace(layers=[]),
        lm_head=SimpleNamespace(weight=bad_w),
    )
    target_reasons = spec.SPEC.model_disable_reasons(bad_target_lm, hf_config)
    assert any("lm_head.weight" in r for r in target_reasons)


def test_built_handles_expose_contract_surface():
    ctx = SimpleNamespace(widths=(5, 10, 20, 64), deadline_s=30.0)
    built = runtime.build(SimpleNamespace(), ctx)
    for attr in (
        "draft_sampler",
        "draft_loop",
        "draft_extend",
        "begin_draft_round",
        "graph_variants",
        "speculative_runtime_hooks",
    ):
        assert hasattr(built, attr) and getattr(built, attr) is None
    assert spec.SPEC.max_rows == 0
    assert built.widths == ()
    assert "slots=" in built.summary()

    verify_fb = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: True)
    )
    ids_5 = torch.zeros((5,), dtype=torch.int64)
    assert built.plan(ids_5, verify_fb) is None
    assert built.forward(None, lambda x: x + 1, 41) == 42

    built_draft = draft.SPEC.build(SimpleNamespace(), SimpleNamespace(), ctx)
    for attr in (
        "draft_sampler",
        "draft_loop",
        "draft_extend",
        "begin_draft_round",
        "graph_variants",
        "speculative_runtime_hooks",
    ):
        assert hasattr(built_draft, attr) and getattr(built_draft, attr) is None
    assert built_draft.widths == ()
    assert built_draft.active is True
    assert "pure-BF16" in built_draft.summary()
    assert built_draft.plan(ids_5, verify_fb) is None
    assert built_draft.forward(None, lambda x: x * 2, 21) == 42


def test_gemm_plan_selects_tgv_for_h4096_projections_and_is_arch_gated():
    assert gemm_plan.TOLERANCES["ll.gemm.bf16.rel"] > 0
    assert runtime.select_gemm_plan((10, 3)) is gemm_plan
    assert runtime.select_gemm_plan((10, 7)) is None
    assert runtime.select_gemm_plan((9, 0)) is None

    for tp_size in (2, 4):
        n_lm = 154880 // tp_size
        e_lm = gemm_plan.entry("lm_head", (n_lm, 4096))
        assert e_lm is not None
        r_lm = gemm_plan.range_at(e_lm, 1)
        assert r_lm is not None and r_lm.kernel == gemm_plan.TGV
        assert gemm_plan.tgv_decision(1, n_lm, 4096) is True

    # Calibrated kda_o_proj uses TGV at small M and cuBLAS at M >= 17 on TP4/TP8
    for k_local in (2048, 1024):
        assert gemm_plan.tgv_decision(5, 4096, k_local) is True
        assert gemm_plan.tgv_decision(32, 4096, k_local) is False

    # TP8 MLA q_b and shared_gate_up TGV dispatch
    assert gemm_plan.tgv_decision(5, 2048, 1536) is True
    assert gemm_plan.tgv_decision(5, 512, 4096) is True


@pytest.mark.parametrize(
    "num_heads,requests,expected_c",
    [(8, 1, 8), (16, 1, 4), (32, 1, 4), (64, 1, 4), (8, 4, 4), (16, 8, 2)],
)
def test_kda_cluster_schedule_supports_glm5_next_heads(num_heads, requests, expected_c):
    sched = kda_verify.select_verify_schedule(
        heads=num_heads,
        requests=requests,
        queries=5,
    )
    assert sched is not None
    early, lanes, occ, cluster_size = sched
    assert early == 0
    assert lanes == 8
    assert occ in (0, 1, 2)
    assert cluster_size == expected_c


def test_moe_and_mhc_constants_match_glm5_next():
    assert moe_constants.NUM_EXPERTS == 288
    assert moe_constants.HIDDEN == 4096
    assert moe_constants.TOP_K == 8
    assert moe_constants.SWIGLU_LIMIT == 10.0
    assert moe_constants.MOE_FLASH_MAX_M == 16
    assert moe_runtime.mega_nvfp4_moe_max_m() == 16
    assert moe_constants.MAX_ROWS == 32
    assert moe_constants.SUPPORTED_INTER == (256, 512, 1024)
    assert mhc_api.ONESHOT_AR_MHC_HIDDEN == 4096
    assert mhc_api.ONESHOT_AR_MHC_HC_MULT == 4
    assert mhc_api.ONESHOT_AR_MHC_MAX_M == 32


def test_oneshot_ar_mhc_fail_stop_deadline_contract():
    mhc_dir = Path(mhc_api.__file__).resolve().parent
    cuh = (mhc_dir / "oneshot_ar_mhc_sm103.cuh").read_text()
    cu = (mhc_dir / "oneshot_ar_mhc_sm103.cu").read_text()
    tp8_cu = (mhc_dir / "oneshot_mnnvl_tp8_sm103.cu").read_text()

    assert "kMaxSpin" not in cuh
    assert "%globaltimer" in cuh
    assert "__trap()" in cuh
    assert "ONESHOT_AR_MHC_TP8_DEADLINE_NS" not in tp8_cu
    assert "deadline_ns" in cu and "deadline_ns" in tp8_cu

    for bad_deadline in (0.0, -5.0):
        with pytest.raises(ValueError, match="deadline_s"):
            mhc_api.prepare_oneshot_ar_mhc_runtime(deadline_s=bad_deadline)


def test_scoped_build_env_restores_process_environment(monkeypatch):
    for key in ("MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL"):
        monkeypatch.delenv(key, raising=False)

    with sm103._scoped_build_env():
        assert os.environ["MAX_JOBS"] == "8"
        assert os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] == "8"
    assert "MAX_JOBS" not in os.environ
    assert "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ

    # Preserves caller-provided values and restores on exception too.
    monkeypatch.setenv("MAX_JOBS", "4")
    with pytest.raises(RuntimeError):
        with sm103._scoped_build_env():
            assert os.environ["MAX_JOBS"] == "4"
            assert os.environ["CMAKE_BUILD_PARALLEL_LEVEL"] == "8"
            raise RuntimeError("boom")
    assert os.environ["MAX_JOBS"] == "4"
    assert "CMAKE_BUILD_PARALLEL_LEVEL" not in os.environ


def test_build_prepares_all_active_target_and_draft_slots_without_mutating_modules():
    mhc_state = SimpleNamespace(h_res=None, h_post=None)
    edge = SimpleNamespace(
        incoming=SimpleNamespace(
            need=SimpleNamespace(read=SimpleNamespace(state=mhc_state))
        )
    )
    attn_boundary = SimpleNamespace(plan=SimpleNamespace(edges={"ordinary": edge}))
    moe_experts = SimpleNamespace(quant_method=SimpleNamespace())
    kda_attn = SimpleNamespace(attn=SimpleNamespace())
    layer = SimpleNamespace(
        mlp=SimpleNamespace(experts=moe_experts),
        self_attn=kda_attn,
        is_linear_attn=True,
        hc_attn_fn=object(),
        hc_ffn_fn=object(),
        attn_boundary=attn_boundary,
    )
    target_model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    ctx = SimpleNamespace(widths=(5, 10, 15), deadline_s=45.0)
    kda_router = object()

    with (
        patch.object(runtime, "prepare_nvfp4_moe_layer", return_value=True) as prep_moe,
        patch.object(
            runtime, "prepare_oneshot_ar_mhc_runtime", return_value=object()
        ) as prep_mhc,
        patch.object(
            runtime, "attach_to_glm5_next_layer", return_value=kda_router
        ) as prep_kda,
        patch.object(runtime, "select_gemm_plan", return_value=gemm_plan),
        patch.object(runtime_hooks, "install_target_hooks") as install_target,
    ):
        built = runtime.build(target_model, ctx)
        prep_moe.assert_called_once_with(moe_experts, moe_experts.quant_method)
        prep_mhc.assert_called_once_with(deadline_s=45.0)
        prep_kda.assert_called_once_with(kda_attn)
        install_target.assert_called_once_with(
            frozenset({"moe_flash", "oneshot_ar_mhc", "kda_cluster", "gemm_tgv"})
        )
        assert id(layer.mlp) in runtime_hooks._MOE_FLASH_MODULES
        assert runtime_hooks._MHC_LAYER_STATES[id(layer)] is mhc_state
        assert runtime_hooks._KDA_ROUTERS[id(kda_attn)] is kda_router
        assert runtime_hooks._GEMM_PLAN is gemm_plan
        # No monkey-patched private attributes on SGLang modules.
        assert not hasattr(layer.mlp, "_glm5_next_moe_flash")
        assert not hasattr(layer, "_glm5_next_oneshot_mhc")
        assert not hasattr(layer, "_glm5_next_mhc_state")
        assert not hasattr(kda_attn, "_kda_cluster_router")
        assert built.prepared_layers == {
            "gemm_tgv": 1,
            "kda_cluster": 1,
            "moe_flash": 1,
            "oneshot_ar_mhc": 1,
        }

    draft_attn_boundary = SimpleNamespace()
    draft_model = SimpleNamespace(
        model=SimpleNamespace(
            eh_proj=SimpleNamespace(weight=torch.empty((4, 8), dtype=torch.bfloat16)),
            decoder=SimpleNamespace(attn_boundary=draft_attn_boundary),
        )
    )
    with (
        patch.object(
            draft, "install_row_parallel_eh_proj", return_value=True
        ) as prep_eh,
        patch.object(runtime_hooks, "install_draft_hooks") as install_draft,
    ):
        built_draft = draft.SPEC.build(draft_model, SimpleNamespace(), ctx)
        prep_eh.assert_called_once_with(draft_model)
        install_draft.assert_called_once_with()
        assert id(draft_attn_boundary) in runtime_hooks._DRAFT_ROWSELECT_BOUNDARIES
        assert not hasattr(draft_attn_boundary, "_glm5_next_draft_rowselect")
        assert built_draft.active is True


def test_kda_attach_does_not_mutate_layer_attributes():
    layer = SimpleNamespace(dt_bias=torch.zeros(4))
    linear_attn = SimpleNamespace(attn=layer)
    assert kda_integration.attach_to_glm5_next_layer(linear_attn) is None
    assert not hasattr(layer, "_k3_fused_decode_args")
    assert not hasattr(layer, "_kda_cluster_router")
    assert not hasattr(linear_attn, "_kda_cluster_router")


def test_gemm_tgv_hook_inert_when_inactive_and_active_when_enabled():
    orig_called = []

    def fake_orig(m, n, k):
        orig_called.append((m, n, k))
        return False

    # Inactive: must pass straight through to original.
    assert (
        runtime_hooks._around_use_cutedsl_bf16_gemm(fake_orig, 5, 4096, 2048) is False
    )
    assert orig_called == [(5, 4096, 2048)]

    # Active with SM103 plan: overrides without calling original.
    runtime_hooks._ACTIVE_SLOTS.add("gemm_tgv")
    runtime_hooks.set_gemm_plan(gemm_plan)
    assert runtime_hooks._around_use_cutedsl_bf16_gemm(fake_orig, 5, 4096, 2048) is True
    assert len(orig_called) == 1
    assert runtime_hooks.slot_invocation_counts().get("gemm_tgv", 0) == 1

    # With no arch plan (e.g., SM107), passes through to original.
    runtime_hooks.set_gemm_plan(None)
    assert (
        runtime_hooks._around_use_cutedsl_bf16_gemm(fake_orig, 5, 4096, 2048) is False
    )
    assert len(orig_called) == 2


def test_launch_mega_moe_fp32_passes_keyword_args_for_bypassed_and_standard():
    import inspect

    from sgl_nvidia_mega.glm5_next.sm103.moe.mega_moe_flash_runtime import (
        MegaMoeFlashRuntime,
    )

    sig = inspect.signature(MegaMoeFlashRuntime.launch_moe_to_fp32)
    calls = []

    class _FakeRuntime:
        def launch_moe_to_fp32(self, **kwargs):
            sig.bind(self, **kwargs)
            calls.append(kwargs)
            return torch.zeros((2, 4), dtype=torch.float32)

    class _FakeFmt:
        BYPASSED = "bypassed"
        STANDARD = "standard"

    fake_topk_mod = SimpleNamespace(TopKOutputFormat=_FakeFmt)
    bias = torch.zeros((4,), dtype=torch.bfloat16)
    moe_unfused = SimpleNamespace(
        experts=SimpleNamespace(),
        topk=SimpleNamespace(
            e_score_correction_bias=bias,
            topk_config=SimpleNamespace(apply_routed_scaling_factor_on_output=False),
        ),
        routed_scaling_factor=2.5,
    )
    moe_fused = SimpleNamespace(
        experts=SimpleNamespace(),
        topk=SimpleNamespace(
            e_score_correction_bias=bias,
            topk_config=SimpleNamespace(apply_routed_scaling_factor_on_output=True),
        ),
        routed_scaling_factor=2.5,
    )
    hs = torch.zeros((2, 4), dtype=torch.bfloat16)
    logits = torch.zeros((2, 4), dtype=torch.float32)
    rt = _FakeRuntime()

    with patch.dict(sys.modules, {"sglang.srt.layers.moe.topk": fake_topk_mod}):
        runtime_hooks._launch_mega_moe_fp32(
            rt,
            moe_unfused,
            hs,
            SimpleNamespace(format=_FakeFmt.BYPASSED, router_logits=None),
            logits,
        )
        ids = torch.zeros((2, 2), dtype=torch.int32)
        weights = torch.ones((2, 2), dtype=torch.float32)
        runtime_hooks._launch_mega_moe_fp32(
            rt,
            moe_unfused,
            hs,
            SimpleNamespace(
                format=_FakeFmt.STANDARD, topk_ids=ids, topk_weights=weights
            ),
            None,
        )
        runtime_hooks._launch_mega_moe_fp32(
            rt,
            moe_fused,
            hs,
            SimpleNamespace(
                format=_FakeFmt.STANDARD, topk_ids=ids, topk_weights=weights
            ),
            None,
        )
        with pytest.raises(RuntimeError, match="unexpected topk_output.format"):
            runtime_hooks._launch_mega_moe_fp32(
                rt,
                moe_fused,
                hs,
                SimpleNamespace(format="packed"),
                None,
            )

    assert len(calls) == 3
    assert calls[0]["layer"] is moe_unfused.experts
    assert calls[0]["router_logits"] is logits
    assert calls[0]["routing_bias"] is bias
    assert calls[0]["routed_scaling_factor"] == 2.5
    assert calls[1]["router_logits"] is None
    assert calls[1]["routing_bias"] is None
    assert calls[1]["routed_scaling_factor"] == 2.5
    assert calls[1]["topk_ids"] is ids
    assert calls[1]["topk_weights"] is weights
    assert calls[2]["routed_scaling_factor"] == 1.0


def test_around_moe_forward_normal_handles_both_sglang_signatures():
    orig_calls = []
    flash_calls = []
    hs = torch.zeros((4, 8), dtype=torch.bfloat16)
    logits = torch.zeros((4, 16), dtype=torch.float32)
    fake_topk_out = SimpleNamespace(format="bypassed", router_logits=logits)
    moe = SimpleNamespace(
        is_hash=False,
        gate=lambda x, alloc: logits,
        topk=lambda x, rl: fake_topk_out,
    )

    def fake_orig(self, hidden_states, alloc=None, *args, **kwargs):
        orig_calls.append(kwargs)
        return "orig"

    def fake_run(self, hidden_states, alloc, **kwargs):
        flash_calls.append(kwargs)
        return "flash"

    runtime_hooks._ACTIVE_SLOTS.add("moe_flash")
    runtime_hooks.register_moe_flash_module(moe)
    with (
        patch.object(
            runtime_hooks, "mega_nvfp4_moe_handback_reason", return_value=None
        ),
        patch.object(runtime_hooks, "_run_mega_moe_flash", side_effect=fake_run),
    ):
        # Fast path engages even when SGLang passes leave_output_sum=False.
        out = runtime_hooks._around_moe_forward_normal(
            fake_orig, moe, hs, None, skip_shared_experts=True, leave_output_sum=False
        )
        assert out == "flash"
        assert len(flash_calls) == 1
        assert flash_calls[0]["skip_shared_experts"] is True
        assert flash_calls[0]["router_logits"] is logits
        # Falls through cleanly when leave_output_sum=True without inventing kwargs.
        out2 = runtime_hooks._around_moe_forward_normal(
            fake_orig, moe, hs, None, leave_output_sum=True
        )
        assert out2 == "orig"
        assert orig_calls == [{"leave_output_sum": True}]


@pytest.mark.parametrize(
    "case,expected_substr",
    [
        ("m_too_large", "m_out_of_range"),
        ("missing_routing_bias", "missing_routing_bias"),
        ("grouped_topk", "num_expert_group=4"),
        ("packed_format", "topk_output_format=PACKED"),
        ("fused_shared", "fused_shared_experts"),
        ("batch_invariant", "batch_invariant_mode"),
        ("leave_output_sum", "leave_output_sum"),
    ],
)
def test_moe_handback_never_double_runs_gate_or_topk_and_logs_once(
    case, expected_substr, caplog
):
    class _FakeFmt:
        BYPASSED = "BYPASSED"
        STANDARD = "STANDARD"
        PACKED = "PACKED"

    gate_calls = 0
    topk_calls = 0
    orig_calls = 0

    def _gate(*args, **kwargs):
        nonlocal gate_calls
        gate_calls += 1
        return torch.zeros((4, 16))

    class _TopK:
        def __init__(self, fmt, n_grp, bias):
            self.topk_config = SimpleNamespace(
                output_format=fmt,
                num_expert_group=n_grp,
                correction_bias=bias,
            )

        def __call__(self, *args, **kwargs):
            nonlocal topk_calls
            topk_calls += 1
            return SimpleNamespace(format=self.topk_config.output_format)

        def forward_cuda(self, *args, **kwargs):
            return self(*args, **kwargs)

    experts = SimpleNamespace()
    moe_runtime.register_prepared_moe_layer(
        experts,
        moe_runtime.PreparedMoeLayer(
            fc2_records=torch.zeros(1),
            w2_input_scale_quant=torch.ones(1),
            inter=512,
            swiglu_limit=10.0,
        ),
    )

    fmt = _FakeFmt.PACKED if case == "packed_format" else _FakeFmt.BYPASSED
    n_grp = 4 if case == "grouped_topk" else 1
    bias = None if case == "missing_routing_bias" else torch.zeros(16)
    moe = SimpleNamespace(
        is_hash=False,
        experts=experts,
        num_fused_shared_experts=1 if case == "fused_shared" else 0,
        gate=_gate,
        topk=_TopK(fmt, n_grp, bias),
    )
    m = 20 if case == "m_too_large" else 4
    hs = torch.zeros((m, moe_constants.HIDDEN), dtype=torch.bfloat16)
    extra_kw = {"leave_output_sum": True} if case == "leave_output_sum" else {}

    def _orig(self, hidden_states, alloc=None, *args, **kwargs):
        nonlocal orig_calls
        orig_calls += 1
        return "orig"

    runtime_hooks._ACTIVE_SLOTS.add("moe_flash")
    runtime_hooks.register_moe_flash_module(moe)
    fake_rt = SimpleNamespace(max_m=16)
    fake_topk_mod = SimpleNamespace(TopKOutputFormat=_FakeFmt)
    fake_bi_mod = SimpleNamespace(
        is_batch_invariant_mode_enabled=lambda: case == "batch_invariant"
    )
    fake_ctx_mod = SimpleNamespace(
        get_forward=lambda: SimpleNamespace(flashinfer_trtllm_bypass=True)
    )

    with (
        caplog.at_level(logging.INFO, logger=runtime_hooks.logger.name),
        patch.object(moe_runtime, "get_mega_moe_flash_runtime", return_value=fake_rt),
        patch.dict(
            sys.modules,
            {
                "sglang.srt.layers.moe.topk": fake_topk_mod,
                "sglang.srt.batch_invariant_ops": fake_bi_mod,
                "sglang.srt.runtime_context": fake_ctx_mod,
            },
        ),
    ):
        assert (
            runtime_hooks._around_moe_forward_dual_stream(
                _orig, moe, hs, None, **extra_kw
            )
            == "orig"
        )
        assert (
            runtime_hooks._around_moe_forward_normal(_orig, moe, hs, None, **extra_kw)
            == "orig"
        )

    assert gate_calls == 0
    assert topk_calls == 0
    assert orig_calls == 2
    matching = [
        r.message
        for r in caplog.records
        if "slot moe_flash handing back" in r.message and expected_substr in r.message
    ]
    assert len(matching) == 1, matching


@pytest.mark.parametrize(
    "reason_case,expected_substr",
    [
        ("runtime_unavailable", "runtime_unavailable"),
        ("capture_output", "capture_output"),
        ("sp_active", "sp_active"),
        ("input_scattered", "input_scattered"),
        ("batch_invariant", "batch_invariant_mode"),
        ("quant_comm", "quant_communications"),
        ("uses_row_transport", "uses_row_transport"),
        ("m_out_of_range", "m_out_of_range"),
    ],
)
def test_decoder_layer_handback_reasons_materialize_deferred_and_log_once(
    reason_case, expected_substr, caplog
):
    stream = SimpleNamespace(residual=torch.zeros((4, 8)))
    cleared = []
    prev_mhc = SimpleNamespace(
        apply_post=lambda completed, res: completed + res,
        clear_coefficients=lambda: cleared.append(True),
    )
    my_mhc = SimpleNamespace(h_res=None, h_post=None)
    layer = SimpleNamespace(
        ffn_boundary=SimpleNamespace(
            uses_row_transport=lambda fb: reason_case == "uses_row_transport"
        )
    )
    runtime_hooks._ACTIVE_SLOTS.add("oneshot_ar_mhc")
    runtime_hooks.register_mhc_layer(layer, my_mhc)

    fake_rt = (
        None
        if reason_case == "runtime_unavailable"
        else SimpleNamespace(
            max_m=32,
            supports_m=lambda m: reason_case != "m_out_of_range" and m <= 32,
        )
    )
    fake_comm_mod = SimpleNamespace(tensor_model_parallel_all_reduce=lambda x: x + 1)
    fake_bi_mod = SimpleNamespace(
        is_batch_invariant_mode_enabled=lambda: reason_case == "batch_invariant"
    )
    fake_lb_mod = SimpleNamespace(
        get_attn_tp_context=lambda: SimpleNamespace(
            input_scattered=(reason_case == "input_scattered")
        )
    )
    fake_ctx_mod = SimpleNamespace(
        get_forward=lambda: SimpleNamespace(sp_active=(reason_case == "sp_active")),
        get_exec=lambda: SimpleNamespace(
            comm=SimpleNamespace(
                enable_quant_communications=(reason_case == "quant_comm")
            )
        ),
    )
    fake_batch_mod = SimpleNamespace(stream_of=lambda fb: stream)
    fake_prepare_mod = SimpleNamespace(AttentionInputs=object)

    orig_calls = []

    def _orig(self, positions, hidden_states, forward_batch, **kwargs):
        orig_calls.append(hidden_states)
        return ("orig", None)

    hs = torch.zeros((40 if reason_case == "m_out_of_range" else 4, 8))
    cap = object() if reason_case == "capture_output" else None

    with (
        caplog.at_level(logging.INFO, logger=runtime_hooks.logger.name),
        patch.object(runtime_hooks, "get_oneshot_ar_mhc_runtime", return_value=fake_rt),
        patch.dict(
            sys.modules,
            {
                "sglang.srt.distributed.communication_op": fake_comm_mod,
                "sglang.srt.batch_invariant_ops": fake_bi_mod,
                "sglang.srt.layers.layer_boundary": fake_lb_mod,
                "sglang.srt.layers.layer_boundary.prepare": fake_prepare_mod,
                "sglang.srt.layers.layer_boundary.residual.batch": fake_batch_mod,
                "sglang.srt.runtime_context": fake_ctx_mod,
            },
        ),
    ):
        # First call has a stashed deferred FFN output that must be materialized.
        runtime_hooks._stash_deferred_ffn(stream, prev_mhc, torch.ones((4, 8)))
        res1 = runtime_hooks._around_glm5_next_decoder_layer_forward(
            _orig, layer, torch.zeros(4), hs, SimpleNamespace(), capture_output=cap
        )
        # Second call verifies rank-0 once-only logging.
        res2 = runtime_hooks._around_glm5_next_decoder_layer_forward(
            _orig, layer, torch.zeros(4), hs, SimpleNamespace(), capture_output=cap
        )

    assert res1 == ("orig", None) and res2 == ("orig", None)
    assert len(orig_calls) == 2
    assert len(cleared) == 1
    assert torch.equal(orig_calls[0], torch.full((4, 8), 2.0))
    matching = [
        r.message
        for r in caplog.records
        if "slot oneshot_ar_mhc handing back" in r.message
        and expected_substr in r.message
    ]
    assert len(matching) == 1, matching


@pytest.mark.parametrize(
    "case,expected_substr",
    [
        ("idle", "forward_mode=idle"),
        ("not_verify", "forward_mode!=target_verify"),
        ("ragged", "ragged_verify_layout"),
        ("no_spec", "missing_spec_info"),
        ("no_fused_fg", "missing_fused_fg_b_proj"),
        ("replayssm_off", "replayssm_disabled"),
        ("cluster_none", "cluster_unsupported"),
    ],
)
def test_linear_attn_handback_reasons_logged_once(case, expected_substr, caplog):
    router = SimpleNamespace(can_use_cluster=lambda **kw: None)
    linear_attn = SimpleNamespace(attn=SimpleNamespace())
    if case != "no_fused_fg":
        linear_attn.fused_fg_b_proj = SimpleNamespace()
    runtime_hooks._ACTIVE_SLOTS.add("kda_cluster")
    runtime_hooks.register_kda_router(linear_attn, router)

    fm = SimpleNamespace(
        is_idle=lambda: case == "idle",
        is_target_verify=lambda: case not in ("idle", "not_verify"),
    )
    fb = SimpleNamespace(
        forward_mode=fm,
        ragged_verify_layout=object() if case == "ragged" else None,
        spec_info=None if case == "no_spec" else SimpleNamespace(draft_token_num=5),
        batch_size=1,
    )
    fake_ctx_mod = SimpleNamespace(
        get_exec=lambda: SimpleNamespace(
            mamba=SimpleNamespace(
                enable_linear_replayssm_spec=(case != "replayssm_off")
            )
        )
    )
    orig_calls = 0

    def _orig(self, hs, forward_batch, **kwargs):
        nonlocal orig_calls
        orig_calls += 1
        return "orig"

    with (
        caplog.at_level(logging.INFO, logger=runtime_hooks.logger.name),
        patch.dict(sys.modules, {"sglang.srt.runtime_context": fake_ctx_mod}),
    ):
        assert (
            runtime_hooks._around_glm5_next_linear_attn_forward(
                _orig, linear_attn, torch.zeros((5, 8)), fb
            )
            == "orig"
        )
        assert (
            runtime_hooks._around_glm5_next_linear_attn_forward(
                _orig, linear_attn, torch.zeros((5, 8)), fb
            )
            == "orig"
        )

    assert orig_calls == 2
    matching = [
        r.message
        for r in caplog.records
        if "slot kda_cluster handing back" in r.message and expected_substr in r.message
    ]
    assert len(matching) == 1, matching


@pytest.mark.parametrize(
    "case,expected_substr",
    [
        ("no_rawv", "missing_replayssm_rawv"),
        ("ragged", "ragged_verify_layout"),
        ("missing_ring_indices", "missing_replayssm_ring_indices"),
        ("parent_token", "retrieve_parent_token"),
        ("bad_shape", "invalid_verify_shape"),
    ],
)
def test_kda_verify_handback_reasons_materialize_a_full_and_log_once(
    case, expected_substr, caplog
):
    layer = SimpleNamespace(layer_id=0, num_v_heads=4, head_v_dim=8)
    f_a = torch.ones((5, 4))
    g_a = torch.ones((5, 4))
    router = SimpleNamespace(f_b_weight=torch.ones((8, 4)))
    runtime_hooks._ACTIVE_SLOTS.add("kda_cluster")
    runtime_hooks._KDA_CLUSTER_INPUTS[id(layer)] = (router, f_a, g_a)

    cache_params = SimpleNamespace(
        replayssm_rawv=None if case == "no_rawv" else torch.zeros(1)
    )
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            retrieve_parent_token=torch.zeros(1) if case == "parent_token" else None,
            request_units=(
                None
                if case == "missing_ring_indices"
                else torch.tensor([3], dtype=torch.int32)
            ),
        ),
        state_layer_cache=lambda lid: cache_params,
        state_pool=SimpleNamespace(
            replayssm_request_ring=(case == "missing_ring_indices")
        ),
    )
    fb = SimpleNamespace(
        ragged_verify_layout=object() if case == "ragged" else None,
        spec_info=SimpleNamespace(draft_token_num=3 if case == "bad_shape" else 5),
    )

    seen_a = []

    def _orig(self, lyr, forward_batch, mixed_qkv, a, b):
        seen_a.append(a)
        return "orig"

    with caplog.at_level(logging.INFO, logger=runtime_hooks.logger.name):
        assert (
            runtime_hooks._around_kda_forward_target_verify(
                _orig,
                backend,
                layer,
                fb,
                torch.zeros((5, 16)),
                f_a.unsqueeze(0),
                torch.zeros((1, 5, 4)),
            )
            == "orig"
        )
        assert (
            runtime_hooks._around_kda_forward_target_verify(
                _orig,
                backend,
                layer,
                fb,
                torch.zeros((5, 16)),
                f_a.unsqueeze(0),
                torch.zeros((1, 5, 4)),
            )
            == "orig"
        )

    assert len(seen_a) == 2
    assert seen_a[0].shape == (1, 5, 8)
    assert id(layer) not in runtime_hooks._KDA_CLUSTER_CONSUMED
    assert not hasattr(layer, "_kda_cluster_inputs")
    assert not hasattr(layer, "_kda_cluster_consumed")
    matching = [
        r.message
        for r in caplog.records
        if "slot kda_cluster handing back" in r.message and expected_substr in r.message
    ]
    assert len(matching) == 1, matching


@pytest.mark.parametrize(
    "request_ring,verify_scratch_rows",
    [
        (False, None),
        (True, None),
        (True, torch.tensor([11, 0], dtype=torch.int32)),
    ],
)
def test_kda_verify_threads_request_ring_indices_and_preserves_slot_mode(
    request_ring, verify_scratch_rows
):
    layer = SimpleNamespace(layer_id=0, num_v_heads=2, head_v_dim=4)
    f_a = torch.ones((10, 4))
    g_a = torch.ones((10, 4))
    calls = []

    def _forward_verify(**kwargs):
        calls.append(kwargs)
        return torch.zeros((10, 8)), "kda_cluster_c4"

    router = SimpleNamespace(
        f_b_weight=torch.ones((8, 4)),
        forward_verify=_forward_verify,
    )
    runtime_hooks._ACTIVE_SLOTS.add("kda_cluster")
    runtime_hooks._KDA_CLUSTER_INPUTS[id(layer)] = (router, f_a, g_a)

    cache_indices = torch.tensor([7, 9, 0], dtype=torch.int32)
    default_scratch = torch.tensor([0, 1, 2], dtype=torch.int32)
    request_units = torch.tensor([11, -1, -1], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 5, 10], dtype=torch.int32)
    conv_window = torch.zeros(1)
    rings = tuple(torch.zeros(1) for _ in range(4))
    cache_params = SimpleNamespace(
        conv=(torch.zeros(1),),
        temporal=torch.zeros(1),
        intermediate_conv_window=(conv_window,),
        replayssm_rawv=rings[0],
        replayssm_rawk=rings[1],
        replayssm_g=rings[2],
        replayssm_beta=rings[3],
    )
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            retrieve_parent_token=None,
            request_units=request_units if request_ring else None,
            verify_scratch_rows=verify_scratch_rows,
        ),
        verify_intermediate_state_indices=default_scratch,
        req_to_token_pool=SimpleNamespace(size=16),
        state_layer_cache=lambda lid: cache_params,
        state_pool=SimpleNamespace(replayssm_request_ring=request_ring),
    )
    fb = SimpleNamespace(
        ragged_verify_layout=None,
        spec_info=SimpleNamespace(draft_token_num=5),
        req_pool_indices=torch.tensor([11, 0], dtype=torch.int32),
    )

    orig_calls = 0

    def _orig(*args, **kwargs):
        nonlocal orig_calls
        orig_calls += 1
        return "orig"

    seen_scratch_arg = []

    def _fake_select(default_idx, req_idx, valid_fn, pool_size, req_scratch=None):
        seen_scratch_arg.append(req_scratch)
        return req_scratch if req_scratch is not None else default_idx

    fake_utils = SimpleNamespace(select_verify_intermediate_state_indices=_fake_select)
    with patch.dict(
        sys.modules, {"sglang.srt.layers.attention.linear.utils": fake_utils}
    ):
        out = runtime_hooks._around_kda_forward_target_verify(
            _orig,
            backend,
            layer,
            fb,
            torch.zeros((10, 24)),
            f_a.unsqueeze(0),
            torch.zeros((1, 10, 2)),
        )

    assert orig_calls == 0
    assert out.shape == (1, 10, 2, 4)
    assert id(layer) in runtime_hooks._KDA_CLUSTER_CONSUMED
    assert runtime_hooks.slot_invocation_counts().get("kda_cluster") == 1
    assert len(calls) == 1
    assert seen_scratch_arg == [verify_scratch_rows]
    assert torch.equal(calls[0]["state_slots"], cache_indices[:2])
    expected_scratch = (
        verify_scratch_rows[:2]
        if verify_scratch_rows is not None
        else default_scratch[:2]
    )
    assert torch.equal(calls[0]["scratch_rows"], expected_scratch)
    if request_ring:
        assert torch.equal(calls[0]["ring_indices"], request_units[:2])
    else:
        assert calls[0]["ring_indices"] is None


def test_kda_router_and_executor_forward_ring_indices_separately():
    heads, dim, requests, query_width = 2, 256, 2, 5
    tokens = requests * query_width
    router = kda_integration.KdaClusterVerifyRouter.__new__(
        kda_integration.KdaClusterVerifyRouter
    )
    router.heads = heads
    router.head_dim = 128
    router.dim = dim
    router.lower_bound = -5.0
    router.eps = 1e-5
    router.f_b_weight = torch.zeros((dim, 128), dtype=torch.bfloat16)
    router.g_b_weight = torch.zeros((dim, 128), dtype=torch.bfloat16)
    router.onorm_weight_fp32 = torch.ones((128,), dtype=torch.float32)
    router.conv_weights_2d = torch.zeros((3 * dim, 4), dtype=torch.float32)
    router.a_log_1d = torch.zeros((heads,), dtype=torch.float32)
    router.dt_bias_1d = torch.zeros((dim,), dtype=torch.float32)

    executor_calls = []

    class _FakeExecutor:
        def run(self, *args, **kwargs):
            executor_calls.append(kwargs)
            return torch.zeros((tokens, dim), dtype=torch.bfloat16)

    router.executor = _FakeExecutor()

    state_slots = torch.tensor([7, 9, 0], dtype=torch.int32)
    scratch_rows = torch.tensor([0, 1, 2], dtype=torch.int32)
    ring_indices = torch.tensor([11, -1, -1], dtype=torch.int32)
    common_kw = dict(
        mixed_qkv=torch.zeros((tokens, 3 * dim), dtype=torch.bfloat16),
        f_a=torch.zeros((tokens, 128), dtype=torch.bfloat16),
        g_a=torch.zeros((tokens, 128), dtype=torch.bfloat16),
        beta=torch.zeros((tokens, heads), dtype=torch.bfloat16),
        conv_state=torch.zeros((16, 3, 3 * dim), dtype=torch.bfloat16),
        ssm_state=torch.zeros((16, heads, 128, 128), dtype=torch.float32),
        state_slots=state_slots,
        scratch_rows=scratch_rows,
        conv_window=torch.zeros((4, query_width, 3, 3 * dim), dtype=torch.bfloat16),
        rings=(
            torch.zeros((16, heads, query_width, 128), dtype=torch.bfloat16),
            torch.zeros((16, heads, query_width, 128), dtype=torch.bfloat16),
            torch.zeros((16, heads, query_width, 128), dtype=torch.float32),
            torch.zeros((16, heads, query_width), dtype=torch.float32),
        ),
        cu_seqlens=torch.tensor([0, 5, 10], dtype=torch.int32),
        query_width=query_width,
    )

    # Cluster path forwards ring_indices verbatim (both None and separate tensor).
    _, tag = router.forward_verify(
        **common_kw, ring_indices=ring_indices, force_schedule=(0, 8, 0, 4)
    )
    assert tag == "kda_cluster_c4"
    assert torch.equal(executor_calls[0]["ring_indices"], ring_indices)

    _, _ = router.forward_verify(
        **common_kw, ring_indices=None, force_schedule=(0, 8, 0, 4)
    )
    assert executor_calls[1]["ring_indices"] is None

    # C=1 fall-through forwards ring_indices[:requests] to fused_kda_decode_mtp_dspark.
    dspark_calls = []

    def _fake_dspark(**kwargs):
        dspark_calls.append(kwargs)
        return torch.zeros((1, tokens, heads, 128), dtype=torch.bfloat16)

    fake_mod = SimpleNamespace(fused_kda_decode_mtp_dspark=_fake_dspark)
    with patch.dict(
        sys.modules, {"sglang.kernels.ops.attention.kda_decode_mtp": fake_mod}
    ):
        _, tag_ring = router.forward_verify(
            **common_kw, ring_indices=ring_indices, allow_cluster=False
        )
        _, tag_slot = router.forward_verify(
            **common_kw, ring_indices=None, allow_cluster=False
        )
    assert tag_ring == "kda_decode_mtp_fused_onorm"
    assert tag_slot == "kda_decode_mtp_fused_onorm"
    assert torch.equal(dspark_calls[0]["replayssm_ring_indices"], ring_indices[:2])
    assert torch.equal(dspark_calls[0]["intermediate_state_indices"], scratch_rows[:2])
    assert dspark_calls[1]["replayssm_ring_indices"] is None

    # PreparedGlmKdaVerify binds args[23] to ring_indices[:requests] when provided,
    # state_slots[:requests] placeholder otherwise, and fails fast on invalid inputs.
    exe = kda_verify.PreparedGlmKdaVerify.__new__(kda_verify.PreparedGlmKdaVerify)
    exe.heads = heads
    exe.dim = dim
    exe.device = SimpleNamespace(index=0)
    exe.has_bias = False
    exe.conv_dim_first = False
    exe.gate_mode = 0
    exe.fast_math = False
    exe.zero_slot_valid = True
    exe.weights = (
        torch.zeros((3, 4, dim), dtype=torch.float32),
        torch.zeros((dim,), dtype=torch.float32),
        router.f_b_weight,
        router.a_log_1d,
        router.dt_bias_1d,
        router.onorm_weight_fp32,
    )
    exe.scalars = (-5.0, 128**-0.5, 1e-5)

    compile_flags = []
    launch_args = []

    def _fake_compile(*args):
        compile_flags.append(args[9])
        return lambda *a: launch_args.append(a)

    fake_deps = (
        None,
        None,
        None,
        None,
        None,
        lambda t: tuple(t.shape),
        lambda dev: "stream",
        lambda t, align: t,
    )
    with (
        patch.object(kda_verify, "_cute_deps", return_value=fake_deps),
        patch.object(
            kda_verify, "_compile_verify_executable", side_effect=_fake_compile
        ),
    ):
        run_kw = dict(
            conv_state=common_kw["conv_state"],
            ssm_state=common_kw["ssm_state"],
            state_slots=state_slots,
            scratch_rows=scratch_rows,
            conv_window=common_kw["conv_window"],
            rings=common_kw["rings"],
            query_width=query_width,
            schedule=(0, 8, 0, 4),
        )
        exe.run(
            common_kw["mixed_qkv"],
            common_kw["f_a"],
            common_kw["beta"],
            torch.zeros((tokens, dim), dtype=torch.bfloat16),
            ring_indices=ring_indices,
            **run_kw,
        )
        exe.run(
            common_kw["mixed_qkv"],
            common_kw["f_a"],
            common_kw["beta"],
            torch.zeros((tokens, dim), dtype=torch.bfloat16),
            ring_indices=None,
            **run_kw,
        )
        with pytest.raises(ValueError, match="ring_indices"):
            exe.run(
                common_kw["mixed_qkv"],
                common_kw["f_a"],
                common_kw["beta"],
                torch.zeros((tokens, dim), dtype=torch.bfloat16),
                ring_indices=ring_indices.to(torch.int64),
                **run_kw,
            )
        with pytest.raises(ValueError, match="ring_indices"):
            exe.run(
                common_kw["mixed_qkv"],
                common_kw["f_a"],
                common_kw["beta"],
                torch.zeros((tokens, dim), dtype=torch.bfloat16),
                ring_indices=ring_indices[:1],
                **run_kw,
            )

    assert compile_flags == [True, False]
    # args[8] = state_slots, args[17] = scratch_rows, args[23] = ring_indices
    assert torch.equal(launch_args[0][8], state_slots[:2])
    assert torch.equal(launch_args[0][17], scratch_rows[:2])
    assert torch.equal(launch_args[0][23], ring_indices[:2])
    assert torch.equal(launch_args[1][23], state_slots[:2])


def test_no_sglang_opt_env_flags_in_glm5_next_package():
    pkg_root = Path(spec.__file__).resolve().parent
    for path in sorted(pkg_root.rglob("*.py")):
        text = path.read_text()
        assert "SGLANG_OPT_" not in text, f"unexpected SGLANG_OPT_* in {path}"


def test_sm103_dir_isolation_and_no_legacy_ll_dir():
    pkg_root = Path(spec.__file__).resolve().parent
    assert not (pkg_root / "ll").exists()
    for path in sorted((pkg_root / "sm103").rglob("*")):
        if path.suffix not in (".py", ".cu", ".cuh"):
            continue
        text = path.read_text().lower()
        assert "sm107" not in text and "sm_107" not in text, str(path)
