# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Decode speed of GLM-5.3-Flash (NVFP4) with ``--enable-nvidia-megakernel`` against
native SGLang on 4 x GB300 (TP4, MTP 4 steps / 5 draft tokens).

The accuracy half of the pair is ``test_glm5_next_server.py``; correctness is judged
there, not here. Both arms run the exact same SGLang, checkpoint, launch arguments
(``glm5_next_server.args_for_tp(4)``), and one measurement-only override:
``SGLANG_SIMULATE_ACC_LEN`` (default ``3.95``) so both arms execute the same number of
verify steps per token (never an accuracy setting).

Each arm runs one untimed warm-up pass and ``PASSES`` (default 3) timed passes of
``benchmark/static_table.py`` with fresh prompt seeds (``--salt``) and alternating point
order. Points cover concurrency 1 and 3 (inside ``moe_flash`` M<=16 and
``oneshot_ar_mhc`` M<=32) and concurrency 8 (40 verify rows, outside both boundaries).

Rules per concurrency point (spread = half range over mean across passes):
- Covered concurrency (1): candidate's slowest pass must beat baseline's fastest pass.
- Other points (3, 8): candidate's mean must not fall below baseline's mean by more than
  max(3%, baseline_spread + candidate_spread).
- Engagement: candidate log contains target/draft active lines and all 6 slot engaged
  lines; baseline log contains no megakernel lines.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from glm5_next_server import BOUNDARY_REQUESTS, ENV, MODEL, args_for_tp
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from test_glm5_next_server import (
    ANY_MEGAKERNEL,
    LAUNCH_TIMEOUT,
    SLOT_ENGAGED,
    TARGET_ACTIVE,
    _draft_active_pattern,
)

from sgl_nvidia_mega.plugin import FLAG_CLI

STATIC_TABLE = Path(__file__).resolve().parents[2] / "benchmark" / "static_table.py"
TP_SIZE = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_TP", "4"))
ISL = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_ISL", "8192"))
OSL = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_OSL", "1024"))
CONCURRENCY = [
    int(c)
    for c in os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_CONCURRENCY", "1,3,8"
    ).split(",")
]
PASSES = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_PASSES", "3"))
MIN_PASSES = 3
REGRESSION_FLOOR = 0.03
COVERED_PRIMARY = 1
PASS_TIMEOUT = 1800

# Measurement-only override: both arms accept the same length so both run identical
# verify step counts (output text is meaningless; never used for accuracy).
MEASUREMENT_ENV = {
    "SGLANG_SIMULATE_ACC_LEN": os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_ACC_LEN", "3.95"
    )
}


def _mean_and_spread(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    spread = 0.5 * (max(values) - min(values)) / mean if mean > 0 else 0.0
    return mean, spread


def static_table(url: str, out: Path, salt: str, reverse: bool = False) -> dict:
    """One pass of ``benchmark/static_table.py``: concurrency -> median tps/user."""
    command = [
        sys.executable,
        str(STATIC_TABLE),
        "--base-url",
        url,
        "--isl",
        str(ISL),
        "--osl",
        str(OSL),
        "--conc",
        ",".join(map(str, CONCURRENCY)),
        "--salt",
        salt,
        "--label",
        f"{out.parent.name}-{out.name}",
        "--out",
        str(out),
    ]
    if reverse:
        command.append("--reverse")
    subprocess.run(command, check=True, timeout=PASS_TIMEOUT)
    rows = map(json.loads, (out / "summary.jsonl").read_text().splitlines())
    points = {row["conc"]: row["tps_user_p50"] for row in rows}
    if sorted(points) != sorted(CONCURRENCY):
        raise RuntimeError(f"{out.name} measured {sorted(points)}, not {CONCURRENCY}")
    return points


def measure(url: str, out: Path) -> dict[int, list[float]]:
    """Run one warm-up pass and ``PASSES`` timed passes over ``CONCURRENCY``."""
    static_table(url, out / "warm-up", salt="warm-up")
    passes = [
        static_table(url, out / f"r{i}", salt=f"r{i}", reverse=i % 2 == 0)
        for i in range(1, PASSES + 1)
    ]
    return {c: [points[c] for points in passes] for c in CONCURRENCY}


class TestPerformanceAgainstNativeSGLang(CustomTestCase):
    """Repeated-pass baseline vs candidate decode speed comparison."""

    @classmethod
    def setUpClass(cls):
        if len(set(CONCURRENCY)) != len(CONCURRENCY) or not all(
            1 <= c <= BOUNDARY_REQUESTS for c in CONCURRENCY
        ):
            raise ValueError(
                f"points {CONCURRENCY}: distinct, 1 to {BOUNDARY_REQUESTS}"
            )
        if PASSES < MIN_PASSES:
            raise ValueError(f"{PASSES} passes: rules require at least {MIN_PASSES}")
        cls.passes, cls.logs = {}, {}
        tp_args = args_for_tp(TP_SIZE, max_running_requests=max(CONCURRENCY))
        with tempfile.TemporaryDirectory() as out:
            for arm, flag in (("baseline", []), ("candidate", [FLAG_CLI])):
                files = tuple(
                    tempfile.NamedTemporaryFile("w+", suffix=s)
                    for s in (".out", ".err")
                )
                process = popen_launch_server(
                    MODEL,
                    DEFAULT_URL_FOR_TEST,
                    timeout=LAUNCH_TIMEOUT,
                    other_args=tp_args + flag,
                    env={**os.environ, **ENV, **MEASUREMENT_ENV},
                    return_stdout_stderr=files,
                )
                try:
                    cls.passes[arm] = measure(DEFAULT_URL_FOR_TEST, Path(out) / arm)
                finally:
                    terminate_and_kill_process_tree(process)
                    cls.logs[arm] = "".join(
                        Path(f.name).read_text(errors="replace") for f in files
                    )
                    for f in files:
                        f.close()

        lines = [
            f"\nGLM-5.3-Flash TP{TP_SIZE}; static decode table, {ISL} in / {OSL} out; "
            f"{MEASUREMENT_ENV} on both arms; {PASSES} passes/arm",
            f"{'conc':>6} {'base mean':>12} {'base +-':>9} {'cand mean':>12} "
            f"{'cand +-':>9} {'delta':>9}",
        ]
        for c in sorted(CONCURRENCY):
            bm, bs = _mean_and_spread(cls.passes["baseline"][c])
            cm, cs = _mean_and_spread(cls.passes["candidate"][c])
            delta = (cm - bm) / bm if bm > 0 else 0.0
            lines.append(
                f"{c:>6} {bm:>12.2f} {bs:>8.2%} {cm:>12.2f} {cs:>8.2%} {delta:>+8.2%}"
            )
        lines.append(f"raw passes (tps/user): {cls.passes}")
        print("\n".join(lines), flush=True)

    def test_one_request_is_faster_than_native(self):
        self.assertIn(COVERED_PRIMARY, CONCURRENCY)
        base = self.passes["baseline"][COVERED_PRIMARY]
        cand = self.passes["candidate"][COVERED_PRIMARY]
        self.assertGreater(
            min(cand),
            max(base),
            f"conc=1 candidate slowest pass {min(cand):.2f} did not beat baseline "
            f"fastest pass {max(base):.2f} (base={base}, cand={cand})",
        )

    def test_other_concurrencies_do_not_regress(self):
        others = [c for c in CONCURRENCY if c != COVERED_PRIMARY]
        self.assertTrue(others, "no non-primary concurrency points configured")
        for c in others:
            bm, bs = _mean_and_spread(self.passes["baseline"][c])
            cm, cs = _mean_and_spread(self.passes["candidate"][c])
            margin = max(REGRESSION_FLOOR, bs + cs)
            self.assertGreaterEqual(
                cm,
                bm * (1.0 - margin),
                f"conc={c} candidate mean {cm:.2f} regressed vs baseline {bm:.2f} "
                f"(margin={margin:.2%}, base={self.passes['baseline'][c]}, "
                f"cand={self.passes['candidate'][c]})",
            )

    def test_only_the_candidate_runs_the_megakernel(self):
        cand, base = self.logs["candidate"], self.logs["baseline"]
        self.assertRegex(cand, TARGET_ACTIVE)
        self.assertRegex(cand, _draft_active_pattern(TP_SIZE))
        for name, pattern in SLOT_ENGAGED.items():
            self.assertRegex(
                cand, pattern, f"candidate did not execute glm5_next slot {name!r}"
            )
        self.assertIsNone(ANY_MEGAKERNEL.search(base), "the baseline ran the plugin")


if __name__ == "__main__":
    unittest.main()
