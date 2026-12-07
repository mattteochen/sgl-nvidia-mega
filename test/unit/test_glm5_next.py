# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU unit tests for the GLM-5.3-Flash SM103 megakernel spec, draft, and planners."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

try:
    from sglang.kernels.plugin_kernels.nvidia import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.megakernels import spec as registry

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
    ll,
    runtime,
    spec,
)
from sgl_nvidia_mega.glm5_next.ll import gemm_plan
from sgl_nvidia_mega.glm5_next.runtime import hooks as runtime_hooks
from sgl_nvidia_mega.glm5_next.sm103.kda import verify as kda_verify
from sgl_nvidia_mega.glm5_next.sm103.mhc import api as mhc_api
from sgl_nvidia_mega.glm5_next.sm103.moe import constants as moe_constants
from sgl_nvidia_mega.glm5_next.sm103.moe import mega_moe_flash_runtime as moe_runtime

_ISOLATED_ENVS = (
    plugin.PARITY_SORT_ENV,
    runtime.SLOTS_ENV,
    *runtime.EAGER_TEST_SWITCHES,
    "SGLANG_MB16_A2A_FP8_COMBINE",
)


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTRY", {})
    runtime_hooks.reset_runtime_state()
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


def test_fp8_moe_combine_env_is_refused(monkeypatch):
    monkeypatch.setenv("SGLANG_MB16_A2A_FP8_COMBINE", "1")
    msg = _refusal()
    assert "SGLANG_MB16_A2A_FP8_COMBINE" in msg, msg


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

    ctx = SimpleNamespace(widths=(5, 10))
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
    ctx = SimpleNamespace(widths=(5, 10, 20, 64))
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


def test_gemm_plan_selects_tgv_for_h4096_projections():
    assert ll.tolerances()["ll.gemm.bf16.rel"] > 0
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


def test_build_prepares_all_active_target_and_draft_slots():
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
    ctx = SimpleNamespace(widths=(5, 10, 15))

    with (
        patch.object(runtime, "prepare_nvfp4_moe_layer", return_value=True) as prep_moe,
        patch.object(
            runtime, "prepare_oneshot_ar_mhc_runtime", return_value=object()
        ) as prep_mhc,
        patch.object(
            runtime, "attach_to_glm5_next_layer", return_value=object()
        ) as prep_kda,
        patch.object(runtime_hooks, "install_target_hooks") as install_target,
    ):
        built = runtime.build(target_model, ctx)
        prep_moe.assert_called_once_with(moe_experts, moe_experts.quant_method)
        prep_mhc.assert_called_once_with()
        prep_kda.assert_called_once_with(kda_attn)
        install_target.assert_called_once_with(
            frozenset({"moe_flash", "oneshot_ar_mhc", "kda_cluster", "gemm_tgv"})
        )
        assert getattr(layer.mlp, "_glm5_next_moe_flash", False) is True
        assert getattr(layer, "_glm5_next_oneshot_mhc", False) is True
        assert getattr(layer, "_glm5_next_mhc_state", None) is mhc_state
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
        assert getattr(draft_attn_boundary, "_glm5_next_draft_rowselect", False) is True
        assert built_draft.active is True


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

    # Active: calibrated plan overrides without calling original.
    runtime_hooks._ACTIVE_SLOTS.add("gemm_tgv")
    assert runtime_hooks._around_use_cutedsl_bf16_gemm(fake_orig, 5, 4096, 2048) is True
    assert len(orig_called) == 1
    assert runtime_hooks.slot_invocation_counts().get("gemm_tgv", 0) == 1


def test_launch_mega_moe_fp32_passes_keyword_args_for_bypassed_and_standard():
    import inspect
    import sys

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
        _glm5_next_moe_flash=True,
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
    with (
        patch.object(runtime_hooks, "can_precheck_mega_nvfp4_moe", return_value=True),
        patch.object(runtime_hooks, "can_run_mega_nvfp4_moe", return_value=True),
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


def test_no_sglang_opt_env_flags_in_glm5_next_package():
    pkg_root = Path(spec.__file__).resolve().parent
    for path in sorted(pkg_root.rglob("*.py")):
        text = path.read_text()
        assert "SGLANG_OPT_" not in text, f"unexpected SGLANG_OPT_* in {path}"


def test_sm103_and_ll_dirs_do_not_reference_sm107():
    pkg_root = Path(spec.__file__).resolve().parent
    for subdir in ("ll", "sm103"):
        for path in sorted((pkg_root / subdir).rglob("*")):
            if path.suffix not in (".py", ".cu", ".cuh"):
                continue
            text = path.read_text().lower()
            assert "sm107" not in text and "sm_107" not in text, str(path)
