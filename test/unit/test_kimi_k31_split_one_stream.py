# SPDX-License-Identifier: Apache-2.0
"""The context-split merge on the one-stream schedule (``sm103/dsa/split_merge.cuh``: PDL-launched, waits
before it reads anything, ``release_at_entry`` releases its dependents right after that wait), on 8 or 16 GPUs with
NVLink multicast (one rank per GPU), reusing the cases of test_kimi_k31_split_candidates.py.

Gates, fixed before the first run (every rank, eager x3 then 3 x 50 CUDA-graph replays):
- on one stream: a writer that releases its PDL dependents at entry, spins 100 us and only then writes the local
  scores and candidates the merge reads; the merge with ``release_at_entry``; a PDL dependent that waits and then
  copies the merge's output. Before every run the scores, the candidates, the merged slots and the copy are poisoned.
  After it: the merged slots and the dependent's copy equal the global top-2048 (set equality, -1 after), the local
  scores equal the final ones (none modified).

Mutation to apply by hand (must fail this file): drop the merge's ``griddepcontrol.wait`` (split_merge.cuh): the
merge launches behind the writer's entry release and reads the poisoned candidates.

Run: torchrun --nproc-per-node 8 test/unit/test_kimi_k31_split_one_stream.py, or one srun task per GPU over
several nodes (WORLD_SIZE / RANK / LOCAL_RANK / MASTER_ADDR set). Skipped on the CPU runner and without a launcher.
"""

import importlib.util
import os
from unittest import mock

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SPIN_NS = 100_000


def _cases():
    spec = importlib.util.spec_from_file_location(
        "split_candidates", os.path.join(HERE, "test_kimi_k31_split_candidates.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def late_writer(
        SRC, DST, N, C_SRC, C_DST, NC, BLOCK: tl.constexpr, spin_ns: tl.constexpr
    ):
        tl.extra.cuda.gdc_launch_dependents()  # the merge may launch now; it must wait before reading
        t0 = tl.inline_asm_elementwise(
            "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
        )
        t = t0
        while t - t0 < spin_ns:
            t = tl.inline_asm_elementwise(
                "mov.u64 $0, %globaltimer;",
                "=l",
                [],
                dtype=tl.int64,
                is_pure=False,
                pack=1,
            )
        for start in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
            i = start + tl.arange(0, BLOCK)
            tl.store(DST + i, tl.load(SRC + i, i < N), i < N)
        for start in range(tl.program_id(0) * BLOCK, NC, tl.num_programs(0) * BLOCK):
            i = start + tl.arange(0, BLOCK)
            tl.store(C_DST + i, tl.load(C_SRC + i, i < NC), i < NC)

    @triton.jit
    def waiting_copy(SRC, DST, N, BLOCK: tl.constexpr):
        tl.extra.cuda.gdc_wait()  # as the late MLA query: wait, then read the merge's output
        for start in range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
            i = start + tl.arange(0, BLOCK)
            tl.store(DST + i, tl.load(SRC + i, i < N), i < N)

    return late_writer, waiting_copy


@pytest.mark.parametrize("kind", ["random350k", "owner1"])
@torch.inference_mode()
def test_split_merge_one_stream(kind):
    if not torch.cuda.is_available() or "WORLD_SIZE" not in os.environ:
        pytest.skip("needs 8 or 16 GPUs, one rank per GPU (torchrun or srun)")
    from sgl_nvidia_mega.kimi_k31.dsa.split import SplitMerge

    C = _cases()
    group = C.init()
    world, rank = group.world_size, group.rank_in_group
    if world not in (8, 16):
        pytest.skip(f"the merge runs at 8 or 16 ranks, not {world}")
    with mock.patch(
        "sglang.srt.layers.attention.dsa.dsa_dcp_sharded.megakernel_enabled",
        return_value=True,
    ):
        merge = SplitMerge(group, C.MAX_ROWS)
    if not merge.usable(C.MAX_ROWS):
        pytest.skip(
            f"the merge declined at {world} ranks (multicast / one NVLink clique)"
        )
    case = C.Case(kind, C.SEEDS[0], world, rank, merge.cand_k)
    final_scores = case.scores.clone()
    final_cands = case.local.select(
        final_scores
    ).clone()  # the exact local candidates (checked by that file)
    torch.cuda.synchronize()
    scores, cands = case.scores, case.local.candidates
    copy = torch.empty_like(case.out)
    writer, reader = _kernels()

    def chain():
        scores.fill_(float("nan"))
        cands.fill_(0)  # (0, 0): every rank's position 0, a wrong selection if read
        case.out.fill_(-7)
        copy.fill_(-9)
        writer[(16,)](
            final_scores.view(-1),
            scores.view(-1),
            scores.numel(),
            final_cands.view(-1),
            cands.view(-1),
            cands.numel(),
            BLOCK=1024,
            spin_ns=SPIN_NS,
        )
        merge.run(
            cands,
            scores,
            case.global_lens,
            case.page_table,
            case.out,
            release_at_entry=True,
        )
        # launch_pdl is required: a plain launch would wait for the merge's completion and test nothing
        reader[(16,)](
            case.out.view(-1), copy.view(-1), copy.numel(), BLOCK=1024, launch_pdl=True
        )

    def check(what):
        torch.cuda.synchronize()
        bad = []
        if not torch.equal(scores, final_scores):
            bad.append(f"{what} rank {rank}: local scores differ from the final ones")
        for i in range(case.n):
            n = len(case.expect[i])
            for name, t in (("merged", case.out), ("dependent's copy", copy)):
                if sorted(t[i, :n].tolist()) != case.expect[i] or not bool(
                    (t[i, n:] == -1).all()
                ):
                    bad.append(
                        f"{what} rank {rank} row {i}: {name} slots differ (stale input?)"
                    )
        assert C.all_ok(not bad), bad or "failed on another rank"

    for attempt in range(3):
        chain()
        check(f"eager {attempt}")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chain()
    for attempt in range(3):
        for _ in range(50):
            graph.replay()
        check(f"replay {attempt}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s", "-x"]))
