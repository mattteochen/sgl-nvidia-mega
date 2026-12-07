# SPDX-License-Identifier: Apache-2.0
"""K3.1 sparse MLA core at the real per-rank head count (sparse_mla6.cuh, ported from NV #192): 1-8 heads per rank
(6 at TP16) without padding to 16, split-KV partials (unnormalized FP32 U + (max, sum) per head and split) that
MlaValueFold (sm103/k3/mla/value.py) merges inside the W_UV / gate kernel. dsa/verify.py runs it on the DCP1 sparse
verify path in place of trtllm-gen's 16-head sparse MLA + MlaValue.

Not bitwise equal to trtllm-gen: P stays FP16 (trtllm-gen: E4M3), the partials are unnormalized FP32 (trtllm-gen:
BF16 partials and its own split reduction), and the summation orders differ."""

import math
from functools import cache
from pathlib import Path

import torch

from .scratch import row_buffer

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit", "make_cpp_args"),
}

LOG2E = 1.0 / math.log(2.0)
TOPK = 2048
# Tokens per split (CTA) the kernel compiles for, with the warps of each instantiation (sparse_mla6.cuh
# Binding::with_kernel): T is a multiple of 16 x warps (one 16-token m-tile per warp step), 4 to 6 warps.
WARPS = {64: 4, 80: 5, 96: 6, 128: 4, 256: 4}

# (device index, graph capture id or "eager") keys whose first launch passed the stream check.
_STREAM_CHECKED = set()


def splits(tokens):
    """Splits per row: the last one may end past the 2048 selected slots (80 / 96 tokens); its tail is no slot."""
    return -(-TOPK // tokens)


def tokens_per_split(rows, sms, resident):
    """Tokens per split for ``rows`` query rows on a device of ``sms`` SMs; ``resident[T]``: CTAs of the T instantiation
    resident per SM (sparse_mla6.cuh Binding::resident; 0 = cannot launch). The grid is rows x splits(T) CTAs.

    1. The smallest T whose grid fits one CTA per SM (rows x splits(T) <= sms): the core is latency-bound (each CTA
       gathers its T KV rows of 576 B and runs a short MMA chain), so while SMs are idle more splits shorten every
       CTA's chain, and no SM runs two of its CTAs. 8 rows on 152 SMs: T = 128, 128 CTAs (T = 96 would need 176).
    2. Otherwise the largest T whose grid still fits one wave (rows x splits(T) <= sms x resident[T]): the fewest CTAs
       sharing an SM and the fewest partials for MlaValueFold to read and merge.
    3. Otherwise (no T fits one wave) the largest T: the fewest CTAs and partials.
    Every choice has at least one split (splits(256) = 8)."""
    sizes = sorted(t for t in WARPS if resident[t] > 0)
    if not sizes:
        raise RuntimeError(
            "sparse MLA core: no tokens-per-split instantiation fits an SM"
        )
    one_per_sm = [t for t in sizes if rows * splits(t) <= sms]
    if one_per_sm:
        return one_per_sm[0]
    one_wave = [t for t in sizes if rows * splits(t) <= sms * resident[t]]
    return (one_wave or sizes)[-1]


@cache
def _load(heads):
    import sglang
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(heads)
    return load_jit(
        "k31_sparse_mla6",
        *args,
        cuda_files=[str(Path(__file__).with_suffix(".cuh"))],
        cuda_wrappers=[
            ("run", f"k31_sparse_mla6::Binding<{args}>::run"),
            ("run_checked", f"k31_sparse_mla6::Binding<{args}>::run_checked"),
            ("resident", f"k31_sparse_mla6::Binding<{args}>::resident"),
        ],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
    )


@cache
def _resident(device_index, heads):
    """CTAs per SM of every tokens-per-split instantiation on this device."""
    module = _load(heads)
    with torch.cuda.device(device_index):
        return {t: int(module.resident(t)) for t in WARPS}


def _stream_check_key(device_index):
    """This launch's stream-check key, or None when this device (eager) or this graph capture already passed the check.
    Cost per launch: one cudaStreamIsCapturing and a set lookup (a graph replay runs no Python)."""
    capture = "eager"
    if torch.cuda.is_current_stream_capturing():
        import cuda.bindings.driver as drv

        current = torch.cuda.current_stream(device_index).cuda_stream
        info = drv.cuStreamGetCaptureInfo(drv.CUstream(current))
        if info[0] != drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(
                f"sparse MLA stream check: cuStreamGetCaptureInfo failed ({info[0]})"
            )
        capture = int(info[2])
    key = (device_index, capture)
    return None if key in _STREAM_CHECKED else key


class SparseMla6:
    """Split partials of ``rows`` query rows x ``heads`` (1-8) heads over each row's 2048 selected physical slots.
    ``scratch``: the layer's RowScratch (the partial and stats buffers are its leading rows)."""

    def __init__(self, device, rows, *, heads, scratch=None):
        if (
            not 1 <= heads <= 8
        ):  # the heads are the n = 8 side of one MMA tile (sparse_mla6.cuh)
            raise ValueError(f"sparse MLA core: 1-8 heads per rank, got {heads}")
        self.rows, self.heads = rows, heads
        self.module = _load(heads)
        index = torch.device(device).index
        sms = torch.cuda.get_device_properties(index).multi_processor_count
        self.tokens = tokens_per_split(rows, sms, _resident(index, heads))
        self.splits = splits(self.tokens)
        self.partial = row_buffer(
            scratch,
            "sparse_mla6.partial",
            rows,
            (self.splits, heads, 512),
            torch.float32,
            device,
        )
        self.stats = row_buffer(
            scratch,
            "sparse_mla6.stats",
            rows,
            (self.splits, heads, 2),
            torch.float32,
            device,
        )

    def run(self, query, cache, selected, lengths, scales, stream=None):
        """``query`` [rows, heads, 576] FP8 codes, ``cache`` the page-64 KV pool (FP8 codes, 576 B per slot),
        ``selected`` [rows, 2048] int32 slots (-1 = none), ``lengths`` [rows] causal lengths, ``scales`` the stock
        (bmm1, bmm2) pair; bmm2 is applied by the fold. ``stream``: raw handle of the stream the dependent fold
        launches on (default: torch's current stream). The first launch per device and per graph capture raises,
        launching nothing, unless tvm-ffi launches this core on that stream (the core -> fold PDL edge orders the
        two kernels only on one stream)."""
        rows = self.rows
        q = query.view(torch.uint8).reshape(query.shape[0], -1)[:rows]
        kv = cache.view(torch.uint8).view(-1)
        args = (
            q,
            kv,
            selected[:rows],
            lengths[:rows],
            self.partial,
            self.stats,
            float(scales[0]) * LOG2E,
            self.tokens,
        )
        key = _stream_check_key(kv.device.index)
        if key is None:
            self.module.run(*args)
            return self.partial, self.stats
        if stream is None:
            stream = torch.cuda.current_stream(kv.device).cuda_stream
        self.module.run_checked(*args, int(stream))
        _STREAM_CHECKED.add(key)
        return self.partial, self.stats
