# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The context-split DSA selection with candidates-only local top-k
(``dsa/split.py`` ``LocalIndexer.select`` at width = the merge's cand_k) and the merge's
rescue (``sm103/dsa/split_merge.cuh``, split mode), on 8 or 16 GPUs with NVLink
multicast (one rank per GPU; a multi-node launch of a GB300 NVL72 domain works). Skipped on the
CPU runner and without a launcher.

Every rank builds the same global FP32 score rows, scores its 64-token page stripe
(pages p with p % world == rank, local position l -> global ((l >> 6) * world + rank) << 6
| (l & 63)), selects its candidates and runs the merge. Gates:
- local candidates: the exact local top-cand_k SET (order: score desc, position asc), (0, -1)
  padding past a short row, every rank, every case;
- the local scores are unmodified by the selection and the merge (the rescue rereads them);
- merged slots: every rank writes the global top-2048 (same order) as widened slots
  page_table[p // 64] * 64 + p % 64, -1 after; exact (set equality) on every rank;
- the rescue engaged where it must: rows whose top keys sit on few ranks' pages
  ("owner*" cases, incl. one rank holding more than 2048 keys above the candidates'
  threshold) report the fallback; random rows at 128K / 350K and short rows do not;
- 200 CUDA-graph replays (tags wrap past 255) stay exact.

Run: torchrun --nproc-per-node 8 test/unit/test_kimi_k31_split_candidates.py, or one
srun task per GPU over several nodes (WORLD_SIZE / RANK / LOCAL_RANK / MASTER_ADDR set).
"""

import atexit
import logging
import os
from unittest import mock

import pytest
import torch
import torch.distributed as dist

PAGE, TOPK = 64, 2048
MAX_ROWS = 16
SEEDS = (1234, 1235)


def init():
    import sglang.srt.distributed.parallel_state as ps
    from sglang.srt.runtime_context import get_parallel

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
        ps._WORLD = ps.init_world_group(
            ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
        )
        get_parallel().override_permanently(world_group=ps._WORLD)
        atexit.register(dist.destroy_process_group)
        logging.disable(logging.INFO)
    return ps._WORLD


def keys(scores, pos):
    """The merge's 64-bit order: score descending (-0 ties +0), then position ascending."""
    scores = torch.where(scores == 0, 0.0, scores.float())
    b = scores.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = torch.where(b >= 0x80000000, 0xFFFFFFFF - b, b + 0x80000000)
    return ((ordered - 0x80000000) << 32) | (0xFFFFFFFF - pos.to(torch.int64))


def rows(kind, seed, world):
    """Global score rows, the same on every rank."""
    g = torch.Generator().manual_seed(seed)
    if kind == "random350k":
        return [torch.randn(350000, generator=g) for _ in range(2)]
    if kind == "random128k":
        return [torch.randn(131072, generator=g) for _ in range(8)]
    if kind == "ties":
        return [
            torch.randint(0, 200, (150000 - 1000 * i,), generator=g).float() / 8
            for i in range(4)
        ]
    if kind == "short":
        return [
            torch.randn(n, generator=g)
            for n in (1, 63, 64, 65, 383, 384, 385, 2047, 2048, 2049, 30000)
        ]
    if kind.startswith("owner"):
        # pages of the owner ranks score +10: their keys hold the global top-k, so their
        # 384 candidates cannot certify it; "owner1" puts > 2048 keys above the threshold
        # on one rank (the rescue's select path)
        owners = {"owner1": (3,), "owner3": (1, 3, 6)}[kind]
        out = []
        for n in (350000, 100000):
            x = torch.randn(n, generator=g)
            page_rank = (torch.arange(n) // PAGE) % world
            boost = torch.zeros(n)
            for q in owners:
                boost[page_rank == q] = 10.0
            out.append(x + boost)
        return out
    raise ValueError(kind)


class Case:
    def __init__(self, kind, seed, world, rank, cand_k):
        from sgl_nvidia_mega.kimi_k31.dsa.split import LocalIndexer, local_length

        device = torch.device("cuda", torch.cuda.current_device())
        glob = rows(kind, seed, world)
        self.n = len(glob)
        lens = torch.tensor([x.numel() for x in glob], dtype=torch.int32)
        self.global_lens = lens.to(device)
        max_len = int(lens.max())
        pages = -(-max_len // PAGE)
        self.local = LocalIndexer(
            device,
            requests=self.n,
            query_width=1,
            max_pages=pages,
            world=world,
            rank=rank,
            width=cand_k,
        )
        self.local.local_lengths.copy_(local_length(self.global_lens, rank, world))
        local_pages = -(-pages // world)
        self.scores = torch.full(
            (self.n, local_pages * PAGE), float("-inf"), device=device
        )
        self.expect_local, self.expect = [], []
        g = torch.Generator().manual_seed(seed + 99)
        self.page_table = (
            torch.stack(
                [torch.randperm(4 * pages, generator=g)[:pages] for _ in range(self.n)]
            )
            .to(torch.int32)
            .to(device)
        )
        for i, x in enumerate(glob):
            pos = torch.arange(x.numel())
            mine = ((pos // PAGE) % world) == rank
            lpos, lx = pos[mine], x[mine]  # ascending global position = local order
            self.scores[i, : lx.numel()] = lx.to(device)
            top = (
                lpos[torch.topk(keys(lx, lpos), min(cand_k, lx.numel())).indices]
                if lx.numel()
                else lpos
            )
            self.expect_local.append(sorted(top.tolist()))
            gtop = pos[torch.topk(keys(x, pos), min(TOPK, x.numel())).indices]
            pt = self.page_table[i].cpu().long()
            self.expect.append(sorted((pt[gtop // PAGE] * PAGE + gtop % PAGE).tolist()))
        self.scores_before = self.scores.clone()
        self.out = torch.empty((self.n, TOPK), dtype=torch.int32, device=device)

    def run(self, merge):
        candidates = self.local.select(self.scores)
        merge.run(candidates, self.scores, self.global_lens, self.page_table, self.out)

    def failures(self, rank):
        bad = []
        if not torch.equal(self.scores, self.scores_before):
            bad.append(f"rank {rank}: local scores modified")
        for i in range(self.n):
            got = self.local.candidates[i, :, 1]
            if sorted(got[got >= 0].tolist()) != self.expect_local[i]:
                bad.append(
                    f"rank {rank} row {i}: local candidates are not the exact top-cand_k set"
                )
            n = len(self.expect[i])
            if sorted(self.out[i, :n].tolist()) != self.expect[i]:
                bad.append(f"rank {rank} row {i}: merged slots differ")
            if not bool((self.out[i, n:] == -1).all()):
                bad.append(f"rank {rank} row {i}: padding is not -1")
        return bad


def all_ok(ok):
    flag = torch.tensor([int(ok)])
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


@pytest.mark.parametrize(
    "kind", ["random350k", "random128k", "ties", "short", "owner1", "owner3"]
)
@torch.inference_mode()
def test_split_candidates(kind):
    from sgl_nvidia_mega.kimi_k31.dsa.split import SplitMerge

    if not torch.cuda.is_available() or "WORLD_SIZE" not in os.environ:
        pytest.skip("needs 8 or 16 GPUs, one rank per GPU (torchrun or srun)")
    group = init()
    world, rank = group.world_size, group.rank_in_group
    if world not in (8, 16):
        pytest.skip(f"the merge runs at 8 or 16 ranks, not {world}")
    # SGLang admits 16 ranks only under --enable-nvidia-megakernel (no server config here)
    with mock.patch(
        "sglang.srt.layers.attention.dsa.dsa_dcp_sharded.megakernel_enabled",
        return_value=True,
    ):
        merge = SplitMerge(group, MAX_ROWS)
    if not merge.usable(MAX_ROWS):
        pytest.skip(
            f"the merge declined at {world} ranks (multicast / one NVLink clique)"
        )
    cases = [Case(kind, seed, world, rank, merge.cand_k) for seed in SEEDS]
    for case in cases:
        case.run(merge)
        torch.cuda.synchronize()
        bad = case.failures(rank)
        assert all_ok(not bad), bad or "failed on another rank"
        fell_back = merge.merge.fallback[: case.n].tolist()
        if kind.startswith("owner"):
            assert all(fell_back), fell_back
        elif kind in ("random350k", "random128k", "short"):
            assert not any(fell_back), fell_back

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for case in cases:
            case.run(merge)
    for _ in range(4):
        for _ in range(50):
            graph.replay()
        torch.cuda.synchronize()
        bad = [msg for case in cases for msg in case.failures(rank)]
        assert all_ok(not bad), bad or "failed on another rank"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s", "-x"]))
