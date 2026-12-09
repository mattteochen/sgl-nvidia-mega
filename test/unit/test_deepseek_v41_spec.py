# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DeepSeek-V4.1 spec through SGLang's startup checks on CPU, as the plugin
registers it: the documented setup passes, and every other setup is refused at
argument resolution with each reason named."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
from sglang.srt.environ import envs

try:
    from sglang.kernels.plugin_kernels.nvidia import spec as registry
    from sglang.kernels.plugin_kernels.nvidia.spec import Feature
    from sglang.srt.kernel_plugins.nvidia import binding as guards
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.megakernels import guards
    from sglang.srt.megakernels import spec as registry
    from sglang.srt.megakernels.spec import Feature

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.server_args import ServerArgs

from sgl_nvidia_mega import plugin
from sgl_nvidia_mega.deepseek_v41 import HF_CONFIG, spec

DOCUMENTED = dict(
    model_path="dummy",
    enable_nvidia_megakernel=True,
    tp_size=4,
    kv_cache_dtype="fp8_e4m3",
    speculative_algorithm="DSPARK",
    moe_a2a_backend="none",
    dsv4_attn_backend="flashmla",
    cuda_graph_config=default_cuda_graph_config(),
    engram_config={"placement": "cpu"},
)
# the documented launch's environment (benchmark/README.md)
DOCUMENTED_ENV = {
    "SGLANG_SPEC_TP_SYNC": "rng,-dspark-accept-sample",
}


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.delenv(plugin.PARITY_SORT_ENV, raising=False)
    plugin.register()


def _refusal(hf=None, dtype="bfloat16", isa="sm_103", env=None, **args) -> str:
    """SGLang's resolution step on these arguments: "" when it accepts them, else
    its error message."""
    hf_config = SimpleNamespace(
        architectures=[spec.ARCHITECTURE],
        **{**HF_CONFIG, "model_type": "deepseek_v41", **(hf or {})},
    )
    with (
        contextlib.ExitStack() as stack,
        patch.object(guards, "plugin_reasons", return_value=[]),
        patch.object(guards, "device_isa", return_value=isa),
        patch.object(guards, "model_config_of") as model_config,
        patch.object(spec, "flashinfer_ll_gemm_digest", return_value=None),
        patch.object(spec.importlib.util, "find_spec", return_value=object()),
    ):
        model_config.return_value = SimpleNamespace(hf_config=hf_config, dtype=dtype)
        for name, value in {**DOCUMENTED_ENV, **(env or {})}.items():
            stack.enter_context(getattr(envs, name).override(value))
        try:
            guards.handle_nvidia_megakernel(ServerArgs(**{**DOCUMENTED, **args}))
        except ValueError as e:
            return str(e)
    return ""


def test_the_documented_setup_is_accepted():
    assert _refusal() == ""


@pytest.mark.parametrize(
    "digest",
    ["340e7ddc73a755b0a013e049a57e992e16a7d3d1f51bdeb45d0ceb9f86c502c2"],
    ids=["flashinfer-0.7.6.post1"],
)
def test_known_flashinfer_gemm_sources_are_accepted(digest):
    with (
        patch.object(spec, "flashinfer_ll_gemm_digest", return_value=digest),
        patch.object(spec.importlib.util, "find_spec", return_value=object()),
    ):
        assert spec.toolchain_reasons() == []


@pytest.mark.parametrize(
    "digest",
    [
        "0" * 64,
        "missing",
        # 0.7.3-0.7.5.post1: the epilogues wait on barriers only 0.7.6's base warps arm
        "c9d16930cc99c98d2de57e10882f52611a784268ba497b2b10d613a935a5596c",
    ],
)
def test_unknown_or_missing_flashinfer_gemm_source_is_refused(digest):
    with (
        patch.object(spec, "flashinfer_ll_gemm_digest", return_value=digest),
        patch.object(spec.importlib.util, "find_spec", return_value=object()),
    ):
        reasons = spec.toolchain_reasons()
    assert len(reasons) == 1
    assert spec.FLASHINFER_LL_GEMM in reasons[0]
    assert digest[:12] in reasons[0]


BREAKABLE = with_phase(
    default_cuda_graph_config(), Phase.DECODE, backend=Backend.BREAKABLE
)


@pytest.mark.parametrize(
    "kw, want",
    [
        (dict(tp_size=8), "tp_size 8 with ep_size 1"),
        (dict(tp_size=2), "tp_size 2"),
        (dict(kv_cache_dtype="auto"), "kv_cache_dtype 'auto'"),
        (dict(speculative_algorithm="EAGLE"), "speculative_algorithm 'EAGLE'"),
        (dict(cuda_graph_config=BREAKABLE), "decode CUDA graphs"),
        (dict(isa="sm_100"), "not sm_100"),
    ],
)
def test_each_refusal_names_its_reason(kw, want):
    assert want in _refusal(**kw)


# attention TP8 + MoE TP4 x EP2 over two GB300 trays
TP8_EP2 = dict(
    tp_size=8, ep_size=2, nnodes=2, node_rank=0, dist_init_addr="127.0.0.1:5000"
)


def test_tp8_with_ep2_over_two_trays_is_accepted():
    assert _refusal(**TP8_EP2) == ""
    assert {Feature.MULTI_NODE_TP, Feature.EXPERT_PARALLEL} <= spec.SPEC.features


def test_pd_disaggregation_is_accepted():
    assert Feature.PD_DISAGGREGATION in spec.SPEC.features
    assert _refusal(disaggregation_mode="decode") == ""
    assert _refusal(disaggregation_mode="decode", **TP8_EP2) == ""


@pytest.mark.parametrize(
    "kw, want",
    [
        (dict(TP8_EP2, ep_size=1), "tp_size 8 with ep_size 1"),
        (dict(TP8_EP2, ep_size=4), "tp_size 8 with ep_size 4"),
        (dict(TP8_EP2, ep_size=8), "tp_size 8 with ep_size 8"),
        (dict(ep_size=2), "tp_size 4 with ep_size 2"),
        (dict(ep_size=4), "tp_size 4 with ep_size 4"),
        (
            dict(nnodes=2, node_rank=0, dist_init_addr="127.0.0.1:5000"),
            "TP4 serves one tray",
        ),
        (dict(TP8_EP2, enable_eplb=True), "EPLB"),
    ],
)
def test_every_other_topology_is_refused_with_its_reason(kw, want):
    assert want in _refusal(**kw)


def test_a_replicated_shared_expert_is_refused():
    """The plugin follows SGLang's default shared expert, split over the TP group; the
    replicated one (SGLANG_SHARED_EXPERT_TP1) would change what the posts sum."""
    message = _refusal(env={"SGLANG_SHARED_EXPERT_TP1": True}, **TP8_EP2)
    assert "SGLANG_SHARED_EXPERT_TP1" in message, message


def test_the_topology_table_is_tp4_and_tp8_ep2():
    assert spec.TOPOLOGIES == {(4, 1), (8, 2)}
    assert spec.REQUIREMENTS.tp_sizes == {4, 8}
    for tp, ep in [(4, 1), (8, 2)]:
        cfg = SimpleNamespace(tp_size=tp, ep_size=ep, nnodes=tp // 4, moe_dp_size=1)
        assert spec.topology_reasons(cfg) == []
    cfg = SimpleNamespace(tp_size=8, ep_size=2, nnodes=2, moe_dp_size=2)
    assert spec.topology_reasons(cfg) == ["moe_dp_size 2 is not 1"]


DISABLED = with_phase(
    default_cuda_graph_config(), Phase.DECODE, backend=Backend.DISABLED
)


def test_decode_without_cuda_graphs_is_refused_with_its_reason():
    """The eager forward loses long-context accuracy, so a launch without decode CUDA
    graphs is refused, saying why."""
    message = _refusal(cuda_graph_config=DISABLED)
    assert "decode CUDA graphs 'disabled' is not one of ['full']" in message, message
    assert (
        "the eager forward is not supported yet; enable decode CUDA graphs" in message
    )


@pytest.mark.parametrize(
    "switch, value",
    [
        ("SGLANG_NVIDIA_MEGAKERNEL_PARITY", "1"),
        ("SGLANG_NVIDIA_MEGAKERNEL_FAULT_INJECT", "1:hop_a:5000"),
    ],
)
def test_a_test_only_switch_runs_eager_steps(monkeypatch, switch, value):
    """The stock-parity and hop-fault serving tests step eagerly; only their switches
    let a launch without decode CUDA graphs through."""
    assert switch in spec.EAGER_TEST_SWITCHES
    monkeypatch.setenv(switch, value)
    assert spec.decode_graph_backends() == {"full", "disabled"}
    # SPEC's requirements are read at import, under the server's environment
    requires = msgspec.structs.replace(
        spec.SPEC.requires, decode_graph_backends=spec.decode_graph_backends()
    )
    monkeypatch.setattr(
        spec, "SPEC", msgspec.structs.replace(spec.SPEC, requires=requires)
    )
    assert _refusal(cuda_graph_config=DISABLED) == ""


def test_a_launch_without_the_measured_environment_is_refused():
    """Each variable of the measured launch is named; SGLang's defaults are refused."""
    defaults = {"SGLANG_SPEC_TP_SYNC": "all"}
    message = _refusal(env=defaults, engram_config=None)
    assert message.count("\n  - ") == len(defaults) + 1, message
    for name in (*defaults, "--engram-config"):
        assert name in message


def test_only_per_rank_host_engram_tables_are_accepted():
    """As the option's dict and as SGLang's resolved config; SGLang's default is GPU."""
    for config in ({"placement": "cpu"}, {"placement": "cpu", "replication": "none"}):
        assert spec.engram_reasons(SimpleNamespace(engram_config=config)) == []
    resolved = SimpleNamespace(placement="cpu", replication="none")
    assert spec.engram_reasons(SimpleNamespace(engram_config=resolved)) == []
    for config in (
        None,
        {"placement": "gpu"},
        {"placement": "cpu", "replication": "per_node"},
    ):
        assert spec.engram_reasons(SimpleNamespace(engram_config=config))


def test_the_draft_spec_follows_the_target_spec():
    """The draft shares the target's GPUs and contract version; a drifted copy would
    accept a setup the target refuses, or pass an API check the target fails."""
    from sgl_nvidia_mega.deepseek_v41 import draft, runtime, spec

    assert draft.SPEC.api_version == spec.API_VERSION
    for field in ("isas", "tp_sizes", "dtypes", "decode_graph_backends"):
        assert getattr(draft.SPEC.requires, field) == getattr(spec.SPEC.requires, field)
    # the draft forward's widest step with slot "draft", else SGLang's forward
    assert draft.SPEC.max_rows == (48 if "draft" in runtime.SLOTS else 0)


def test_sm148_lowers_the_targets_sm_floor_by_name(monkeypatch):
    """The target needs GB300's 152 SMs, or a B300's 148 with "sm148" listed, a name
    the slot check knows; the draft needs none."""
    from sgl_nvidia_mega.deepseek_v41 import draft, runtime

    monkeypatch.setattr(spec, "SLOTS", frozenset())
    assert spec.resident_blocks() == 152
    monkeypatch.setattr(spec, "SLOTS", frozenset({"sm148"}))
    assert spec.resident_blocks() == 148
    assert draft.SPEC.requires.resident_blocks == 0
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"sm148"}))
    assert _refusal() == ""
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"sm184"}))
    assert "unknown slot 'sm184'" in _refusal()


def test_shared_down_ll_pad_weight_k_128_preserves_values():
    """Zero-padding an MXFP8 weight along K to a multiple of 128 keeps all original
    codes and 128x4 swizzled scales intact and fills padding columns with zeros."""
    import torch

    from sgl_nvidia_mega.deepseek_v41.sm103.mxfp8_ll import pad_weight_k_128

    n, k = 128, 288
    w = torch.arange(n * k, dtype=torch.int32).fmod(120).to(torch.uint8).view(n, k)
    s_linear = (
        torch.arange(n * (k // 32), dtype=torch.int32)
        .fmod(200)
        .add(1)
        .to(torch.uint8)
        .view(n, k // 32)
    )
    # 128x4 swizzle: [n//128, kb//4, 32, 4, 4] (pad kb to mult of 4 = 12)
    kb_swiz = -(-(k // 32) // 4) * 4
    s_pad = torch.zeros((n, kb_swiz), dtype=torch.uint8)
    s_pad[:, : k // 32] = s_linear
    s_swiz = (
        s_pad.view(n // 128, 4, 32, kb_swiz // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )
    wp, sp = pad_weight_k_128(w, s_swiz)
    assert wp.shape == (n, 384)
    assert torch.equal(wp[:, :k], w)
    assert torch.count_nonzero(wp[:, k:]) == 0
    sp_un = (
        sp.view(n // 128, 384 // 128, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(n, 384 // 32)
    )
    assert torch.equal(sp_un[:, : k // 32], s_linear)
    assert torch.count_nonzero(sp_un[:, k // 32 :]) == 0


def test_shared_down_ll_built_slots_and_width_gating(monkeypatch):
    """built_slots() inspects slot.shared.down_ll_weight, and SharedLL skips weight
    padding when no covered width is within mxfp8_ll.MAX_ROWS."""
    from types import SimpleNamespace

    from sgl_nvidia_mega.deepseek_v41 import runtime
    from sgl_nvidia_mega.deepseek_v41.moe import shared_ll

    facts = SimpleNamespace(routed=True)
    bound_on = {
        "moe": SimpleNamespace(
            slots={
                0: SimpleNamespace(
                    shared=SimpleNamespace(fold=None, down_ll_weight=object()),
                    gate=False,
                    gemm=SimpleNamespace(),
                    router=None,
                )
            }
        ),
        "attention": {},
        "embedding": None,
        "engram": SimpleNamespace(prefetch=None),
    }
    assert runtime.built_slots({}, bound_on, facts)["shared_down_ll"] is True
    bound_off = {
        "moe": SimpleNamespace(
            slots={
                0: SimpleNamespace(
                    shared=SimpleNamespace(fold=None, down_ll_weight=None),
                    gate=False,
                    gemm=SimpleNamespace(),
                    router=None,
                )
            }
        ),
        "attention": {},
        "embedding": None,
        "engram": SimpleNamespace(prefetch=None),
    }
    assert runtime.built_slots({}, bound_off, facts)["shared_down_ll"] is False

    pad_calls = []
    monkeypatch.setattr(
        runtime,
        "SLOTS",
        frozenset({"shared_fold", "shared_fold_quant", "shared_down_ll"}),
    )
    monkeypatch.setattr(shared_ll, "why_not_quant_fold", lambda mlp: "")
    monkeypatch.setattr(shared_ll.mxfp8_ll, "supported", lambda: True)
    monkeypatch.setattr(
        shared_ll.mxfp8_ll,
        "pad_weight_k_128",
        lambda w, s: pad_calls.append(1) or (w, s),
    )
    monkeypatch.setattr(
        shared_ll,
        "SwigluFold",
        lambda *a, **kw: SimpleNamespace(q_stride_ll=kw.get("q_stride_ll", 0)),
    )

    import torch

    mlp = SimpleNamespace(
        shared_experts=SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=torch.zeros((576, 5120), dtype=torch.uint8),
                weight_scale_inv_swizzled=torch.zeros(16, dtype=torch.uint8),
            ),
            down_proj=SimpleNamespace(
                weight=torch.zeros((5120, 288), dtype=torch.uint8),
                weight_scale_inv_swizzled=torch.zeros(16, dtype=torch.uint8),
                bias=None,
            ),
            swiglu_limit=7.0,
        )
    )
    inst = shared_ll.SharedLL(mlp, 48, widths=(16, 32, 48))
    assert inst.down_ll_weight is None
    assert pad_calls == []
