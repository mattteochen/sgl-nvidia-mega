# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The default-on slots: shipped, not opt-in, their dependencies shipped too, the
numerics-changing ones labelled, where a default start takes the attention-TP8 and
layout-dependent ones, and the measurement-only and not-bitwise-without-gain slots
still opt-in."""

import pytest

from sgl_nvidia_mega.deepseek_v41 import plan, runtime

NUMERICS_DEFAULT_ON = {
    "swapab_h8",
    "wo_a_g1",
    "target_lm_head",
    "target_lm_head_mxfp8",
    "attn_q_cluster",
    "draft_shared_ll",
    "wo_b_publish_split",
    "moe_balanced",
    "attn_core_lean",
    "attn_core_lean_window_split",
    "hop_final_collapse",
    "hop_tp8_cluster",
}


def test_the_default_on_slots_are_shipped_and_not_opt_in():
    on = set(runtime.DEFAULT_ON_SLOTS)
    assert on <= set(runtime.SHIPPED_SLOTS)
    assert not on & set(runtime.OPT_IN_SLOTS)
    assert len(runtime.DEFAULT_ON_SLOTS) == len(on) == 44
    assert len(runtime.SHIPPED_SLOTS) == len(set(runtime.SHIPPED_SLOTS)) == 84
    assert runtime.TP8_DEFAULT_SLOTS <= on


def test_the_shipped_list_needs_no_opt_in_slot(monkeypatch):
    monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    assert runtime.slot_reasons() == []


def test_the_numerics_changing_default_slots_are_labelled():
    on = set(runtime.DEFAULT_ON_SLOTS)
    assert on & runtime.NUMERICS_CHANGE_SLOTS == NUMERICS_DEFAULT_ON
    # the bitwise default slots are not labelled
    for slot in (
        "gate_route_early",
        "markov_tail",
        "draft_stage0_table",
        "engram_publish",
        "gemm2_pipe",
        "attn_indexer_logits_q6",
        "gemm2_reg_pool",
        "hop_b_quad_trigger",
        "gemm2_k128_3cta",
        "markov_shard_logits",
        "target_lm_head_xload",
        "shared_down_ll",
    ):
        assert slot in on and slot not in runtime.NUMERICS_CHANGE_SLOTS
    assert runtime.NUMERICS_CHANGE_SLOTS <= set(
        (*runtime.SHIPPED_SLOTS, *runtime.OPT_IN_SLOTS)
    )


@pytest.mark.parametrize(
    "slot",
    [
        # untuned tactics; measurement only
        "lm_head_pinned_tactic",
        "draft_lm_head_mxfp8",
        # no served gain shown
        "hop_b_cap16",
    ],
)
def test_the_remaining_slots_stay_opt_in(slot):
    assert slot in runtime.OPT_IN_SLOTS and slot not in runtime.SHIPPED_SLOTS


def test_no_measurement_only_slot_runs_by_default():
    assert not plan.MEASUREMENT_ONLY_SLOTS & set(runtime.SHIPPED_SLOTS)


def test_the_dropped_slots_are_unknown():
    for slot in ("attn_core_staged", "draft_mx_boundary"):
        assert slot not in (*runtime.SHIPPED_SLOTS, *runtime.OPT_IN_SLOTS)


@pytest.mark.parametrize("slot", sorted(NUMERICS_DEFAULT_ON | {"gate_route_early"}))
def test_a_default_slot_can_be_turned_off(monkeypatch, slot):
    """Listing the shipped slots without one is a valid request (how a user turns a
    default slot off), unless another listed slot needs it."""
    needed_by = {
        "target_lm_head": {"target_lm_head_mxfp8", "target_lm_head_xload"},
        "target_lm_head_mxfp8": {"target_lm_head_xload"},
        "swapab_h8": {"attn_core_lean", "attn_core_lean_window_split"},
        "wo_a_g1": {"attn_core_lean", "attn_core_lean_window_split"},
        "attn_core_lean": {"attn_core_lean_window_split"},
    }
    rest = set(runtime.SHIPPED_SLOTS) - {slot} - needed_by.get(slot, set())
    monkeypatch.setattr(runtime, "SLOTS", frozenset(rest))
    assert runtime.slot_reasons() == []


def test_window_split_requires_core_lean(monkeypatch):
    monkeypatch.setattr(
        runtime, "SLOTS", frozenset({"attn", "attn_core_lean_window_split"})
    )
    assert any(
        "'attn_core_lean_window_split' needs slot 'attn_core_lean'" in r
        for r in runtime.slot_reasons()
    )


@pytest.mark.parametrize(
    "listed, slot, heads, layout, takes",
    [
        (False, "attn_wo_a_fp8", 8, "v4", True),
        (False, "attn_wo_a_fp8", 16, "v4", False),
        (True, "attn_wo_a_fp8", 16, "v4", True),
        (False, "draft_embed", 16, "v4", False),
        (False, "attn_core_lean", 8, "v41_new", True),
        (False, "attn_core_lean", 8, "v4", False),
        (True, "attn_core_lean", 8, "v4", True),
        (False, "gate_route", 16, "v4", True),
    ],
    ids=[
        "tp8_default",
        "tp4_default_left_off",
        "tp4_listed",
        "draft_tp4_default_left_off",
        "core_lean_v41_new",
        "core_lean_v4_left_off",
        "core_lean_listed",
        "other_default_at_tp4",
    ],
)
def test_where_a_default_start_takes_a_slot(
    monkeypatch, listed, slot, heads, layout, takes
):
    """A default start takes the TP8_DEFAULT_SLOTS at 8 local heads only and
    attn_core_lean on the v41_new KV layout only; a listed slot runs where it builds."""
    if listed:
        monkeypatch.setenv(runtime.SLOTS_ENV, slot)
        monkeypatch.setattr(runtime, "SLOTS", frozenset({slot}))
    else:
        monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
        monkeypatch.setattr(runtime, "SLOTS", frozenset(runtime.SHIPPED_SLOTS))
    monkeypatch.setattr(runtime, "kv_layout", lambda: layout)
    assert runtime.default_takes(slot, heads) is takes
    assert (slot in runtime.slots_here(heads)) is takes
