# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The megakernel on SGLang's TP8 one-request verify step: TRT-LLM's ``ServedMegakernel`` with SGLang's buffers.

``SgMegakernel`` keeps the vendored ``prepare`` (configuration agreement, build, workspaces, weight packs) and
``_build`` (one parameter block per replaced layer for the copy it always runs on) and changes what is TRT-LLM's:

* workspaces: ``comm.HopWorkspace`` / ``comm.RlWorkspace`` on SGLang's TP group in place of ``McastGPUBuffer`` (swapped
  in for ``prepare`` only, as the vendored ``_packed_once`` swaps the packers);
* the KV cache: the stages are built on a placeholder pool, then each layer's KV fields are replaced by SGLang's
  buffers, page table and TMA maps (``kv.LayerKv``);
* the per-forward decision: ``begin_sg`` on SGLang's ``ForwardBatch`` (one target-verify request of 8 rows on the
  trtllm_mha verify graph's metadata), called from layer 0; ``run_layer`` launches one replaced layer from that layer's
  own forward and returns ``(stream, next attention input)``, the decoder layer's contract.

The layers are given as facades (``facades``) that expose the attributes the vendored host code reads.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..trtllm_ab93b78.megakernel import layer_mk, rl, serving
from . import comm as sg_comm
from . import kv

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/attention/trtllm_mha_backend.py": (
        "TRTLLMHAAttnBackend",
        "target_verify_metadata",
        "forward_metadata",
        "page_size",
        "is_ragged_verify",
        "max_seq_len_q",
        "page_table",
        "swa_page_table",
        "cache_seqlens_int32",
        "swa_out_cache_loc",
    ),
    "srt/model_executor/forward_context.py": (
        "get_attn_backend",
        "get_req_to_token_pool",
    ),
}

#: The served build of ``serving.DEFAULT_MODE`` reading SGLang's paged KV cache (the vendored library's ``_sg`` modes).
MODE = serving.DEFAULT_MODE[: -len("_s4")] + "_sg_s4"
ROWS = serving.ROWS
HIDDEN = serving.HIDDEN


@contextlib.contextmanager
def sg_workspaces():
    """The vendored code's workspace classes, swapped for ours while ``LayerKernels`` and the rl workspace are made."""
    saved = (layer_mk.HopWorkspace, rl.RlWorkspace)
    layer_mk.HopWorkspace, rl.RlWorkspace = sg_comm.HopWorkspace, sg_comm.RlWorkspace
    try:
        yield
    finally:
        layer_mk.HopWorkspace, rl.RlWorkspace = saved


def mapping_of(tp_rank: int, local_rank: int) -> SimpleNamespace:
    """The fields of TRT-LLM's ``Mapping`` the vendored host code reads, for SGLang's TP8 = EP8 group."""
    return SimpleNamespace(
        tp_rank=int(tp_rank),
        local_rank=int(local_rank),
        tp_size=8,
        moe_ep_size=8,
        pp_size=1,
    )


class SgMegakernel(serving.ServedMegakernel):
    """``serving.ServedMegakernel`` in the served configuration (``serving.install``'s arguments) on SGLang."""

    def __init__(
        self,
        layers: Sequence[object],
        tp_rank: int,
        local_rank: int,
        comm: sg_comm.TpComm,
        mode: str = MODE,
    ):
        super().__init__(
            layers,
            mapping_of(tp_rank, local_rank),
            comm,
            mode=mode,
            early_x=True,
            full_one=True,
            i2b_flags=serving.DEFAULT_I2B_FLAGS,
            final_norm=None,
            edges=False,
            cap_moe=int(serving.DEFAULT_CAP_MOE, 0),
            w1_plan=serving.DEFAULT_W1_PLAN,
            fa_flags=serving.FA_FLAGS,
            fa_entry_pages=0,
            fa_gates_early=False,
            fa_o_replicas=1,
            fa_late_first=serving.FA_LATE_FIRST,
            fh_plan=serving.FH_PLAN,
        )
        self.position_of = {index: pos for pos, index in enumerate(self.indices)}
        self.layer_kv: Dict[
            int, kv.LayerKv
        ] = {}  # by layer index; the pool does not move
        self.sg_bindings: Dict[tuple, Tuple[Dict[int, object], torch.Tensor]] = {}
        self.positions32: Optional[torch.Tensor] = None
        self.last_refusal = (
            "no forward yet"  # why the last forward ran stock ("" = it ran the kernel)
        )
        self._placeholder = None
        # the kernel's DFlash taps (``enable_taps``): layer index -> column block of ``tap_buf``
        self.taps: Dict[int, int] = {}
        self.tap_buf: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------ install
    def prepare(self) -> None:
        with sg_workspaces():
            super().prepare()
        kv.check_build(self.kernels.lib)
        kv.check_build(self.kernels.full_lib)
        self._placeholder = kv.placeholder(self.kernels.ws.arena.device)

    def enable_taps(self) -> List[int]:
        """Every verify forward on the kernel writes ``bf16(stream)`` of the DFlash capture layers
        (``layer_mk.capture_layers``) into ``tap_buf`` (``[8, taps x 8192]``, one column block per layer in layer
        order), as SGLang's layer loop copies them. Before the first binding; returns the tapped layers."""
        assert not self.sg_bindings and self.kernels is not None
        taps = [
            index for index in layer_mk.capture_layers() if index in self.position_of
        ]
        self.taps = {index: k for k, index in enumerate(taps)}
        self.tap_buf = torch.zeros(
            ROWS,
            len(taps) * HIDDEN,
            dtype=torch.bfloat16,
            device=self.kernels.ws.arena.device,
        )
        return taps

    def tap(self, index: int) -> torch.Tensor:
        """Layer ``index``'s tap: a ``[8, 8192]`` view of ``tap_buf`` (row stride ``taps x 8192``)."""
        k = self.taps[index]
        return self.tap_buf[:, k * HIDDEN : (k + 1) * HIDDEN]

    # ------------------------------------------------------------------ bindings
    def _layer_pool(self, layer, md) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._placeholder

    def _layer_kv(self, index: int, md) -> kv.LayerKv:
        """The layer's buffers and its pool's page table of this binding (the maps are made once per layer)."""
        sliding = self.sliding[index]
        mapping = getattr(
            md.pool, "layers_mapping", None
        )  # SWAKVPool: layer -> (index in its pool, sliding)
        assert mapping is not None and bool(mapping[index][1]) == bool(sliding), (
            index,
            sliding,
        )
        table = md.swa_page_table if sliding else md.page_table
        lkv = self.layer_kv.get(index)
        k_buf, v_buf = md.pool.get_key_buffer(index), md.pool.get_value_buffer(index)
        if (
            lkv is None
            or lkv.k.data_ptr() != k_buf.data_ptr()
            or lkv.v.data_ptr() != v_buf.data_ptr()
        ):
            lkv = kv.LayerKv(self.kernels.lib, k_buf, v_buf, table, sliding)
            self.layer_kv[index] = lkv
        else:
            lkv.table = table
        return lkv

    def _build(self, md, positions: torch.Tensor, spec_metadata) -> Dict[int, object]:
        # the kernel's DFlash capture only with ``enable_taps`` (``spec_metadata``); else the taps stay SGLang's
        blocks = super()._build(md, positions, spec_metadata)
        k = self.kernels
        for index in self.indices:
            entry = blocks[index]
            if isinstance(
                entry, dict
            ):  # a one-launch full layer, or a BF16-expert layer (as ``_rl_apply``)
                mk, layer_blocks = entry["mk"], entry.get("one", entry.get("swa"))
            else:
                mk, layer_blocks = k.swa_mk, entry
            rl.apply(mk, layer_blocks, self._layer_kv(index, md).fields())
        blocks["_md"] = (
            md  # the binding's tensors stay alive with its blocks (as ``begin``)
        )
        return blocks

    # ------------------------------------------------------------------ per forward
    def begin_sg(
        self,
        forward_batch,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: torch.Tensor,
    ) -> bool:
        """Whether this forward runs layers 1-60 as the kernel (``last_refusal`` says why not); on True the RoPE
        positions are copied (int32) for the launches. Host-only and the same on every rank: it depends on the batch
        shape, the attention metadata object and the bindings."""
        self.current = None
        self.last_refusal = self._bind(forward_batch, positions, stream, attn_input)
        return not self.last_refusal

    def _checks(
        self,
        forward_batch,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: torch.Tensor,
    ):
        """``(why not, backend, metadata)`` for a verify forward of one request on trtllm_mha ("" = it can run)."""
        from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
        from sglang.srt.model_executor.forward_context import get_attn_backend

        if self.kernels is None:
            return "not built", None, None
        if self.kernels.ws.plan_pos != 0:
            return (
                f"the copy plan is at launch {self.kernels.ws.plan_pos}, not at a forward's start",
                None,
                None,
            )
        mode = forward_batch.forward_mode
        if not mode.is_target_verify() or forward_batch.batch_size != 1:
            return f"{mode.name} batch of {forward_batch.batch_size}", None, None
        if (
            positions.numel() != ROWS
            or tuple(stream.shape) != (ROWS, HIDDEN)
            or stream.dtype != torch.float32
        ):
            return (
                f"stream {tuple(stream.shape)} {stream.dtype} with {positions.numel()} positions",
                None,
                None,
            )
        if (
            attn_input is None
            or attn_input.dtype != torch.bfloat16
            or tuple(attn_input.shape) != (ROWS, HIDDEN)
        ):
            return "the attention input is not bf16 [8, 8192]", None, None
        backend = get_attn_backend()
        if not isinstance(backend, TRTLLMHAAttnBackend):
            return f"attention backend {type(backend).__name__}", None, None
        md = backend.forward_metadata
        if md is None:
            return "no attention metadata", None, None
        if md.is_ragged_verify or md.max_seq_len_q != ROWS:
            return (
                f"ragged {md.is_ragged_verify}, {md.max_seq_len_q} rows per request",
                None,
                None,
            )
        if md.swa_page_table is None or backend.page_size != kv.PAGE:
            return (
                f"page size {backend.page_size}, SWA page table {md.swa_page_table is not None}",
                None,
                None,
            )
        return "", backend, md

    def _bind(
        self,
        forward_batch,
        positions: torch.Tensor,
        stream: torch.Tensor,
        attn_input: torch.Tensor,
    ) -> str:
        reason, backend, md = self._checks(forward_batch, positions, stream, attn_input)
        if reason:
            return reason
        # Only the verify graph's static metadata (its warm-ups bind it before the capture): an eager verify forward
        # makes its own tensors every time and would use up the bindings.
        if md is not backend.target_verify_metadata.get(1):
            return "not the bs-1 verify graph's metadata"
        page_table, swa_page_table, seq = (
            md.page_table,
            md.swa_page_table,
            md.cache_seqlens_int32,
        )
        key = (
            id(md),
            page_table.data_ptr(),
            swa_page_table.data_ptr(),
            seq.data_ptr(),
            positions.data_ptr(),
        )
        binding = self.sg_bindings.get(key)
        if binding is None:
            if (
                torch.cuda.is_current_stream_capturing()
                or len(self.sg_bindings) >= serving.MAX_BINDINGS
            ):
                self.refused_bindings += 1
                return "a binding first seen inside a capture or past the binding limit"
            pos32 = torch.zeros(ROWS, dtype=torch.int32, device=positions.device)
            sg_md = SimpleNamespace(
                kv_lens_cuda_runtime=seq,
                page_table=page_table[:1],
                swa_page_table=swa_page_table[:1],
                pool=backend.token_to_kv_pool,
                metadata=md,
            )
            taps = None
            if self.taps:  # the kernel's DFlash capture (``enable_taps``)
                taps = SimpleNamespace(
                    captured_hidden_states=self.tap_buf,
                    _layer_to_idx=dict(self.taps),
                )
            binding = (self._build(sg_md, pos32, taps), pos32)
            self.sg_bindings[key] = binding
            serving._log(
                f"parameter blocks for verify binding {len(self.sg_bindings)}",
                self.rank,
            )
        self.current, self.positions32 = binding
        self.positions32.copy_(positions.view(-1))
        return ""

    def _launch(
        self,
        index: int,
        blocks,
        x: torch.Tensor,
        res: torch.Tensor,
        pdl: bool = True,
    ) -> None:
        k = self.kernels
        if self.sliding[index]:
            k.run_swa(blocks[index], x.contiguous(), res.contiguous(), pdl=pdl)
        else:
            k.run_full(blocks[index], x.contiguous(), res.contiguous(), pdl=pdl)

    def run_layer(
        self, index: int, x: torch.Tensor, res: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Layer ``index``'s launch: ``(the stream after it, the next layer's attention input)``."""
        blocks = self.current
        assert blocks is not None, "begin_sg first"
        self._launch(index, blocks, x, res)
        pos = self.position_of[index]
        if index == self.indices[-1]:
            self.current = None
            self.forwards += 1
        return self.res_out[pos], self.x_out[pos]
