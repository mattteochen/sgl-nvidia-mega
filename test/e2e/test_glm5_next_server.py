# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3-Flash (NVFP4) on GB300, TP4, MTP 4 steps / 5 draft tokens: the
megakernel against SGLang's own path on the same GSM8K questions.

``TestAccuracyAgainstBaseline`` launches the baseline (no
``--enable-nvidia-megakernel``), scores it, stops it, then launches the candidate
with the flag (and no extra model-specific environment variables) and scores it
the same way: few-shot GSM8K (5 shots, all 1319 test questions, greedy, 512 new
tokens), real speculative acceptance. Two client concurrencies: 3 requests (15
verify rows) keep every step within both ``moe_flash`` (``M <= 16``) and
``oneshot_ar_mhc`` (``M <= 32``); 8 requests (40 verify rows) move the batch
across both boundaries and back. The candidate's log must show every target and
draft slot activated and executed; the baseline's log must show no GLM-5.3-Flash
megakernel lines.
"""

import concurrent.futures
import json
import math
import os
import re
import tempfile
import unittest
from pathlib import Path

import requests
from glm5_next_server import (
    ARGS,
    BOUNDARY_REQUESTS,
    COVERED_REQUESTS,
    ENV,
    MODEL,
    URL,
)
from sglang.test.few_shot_gsm8k import (
    INVALID,
    get_answer_value,
    get_few_shot_examples,
    get_one_example,
)
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.utils import download_and_cache_file, read_jsonl

from sgl_nvidia_mega.glm5_next.runtime import EAGER_TEST_SWITCHES, SLOTS_ENV
from sgl_nvidia_mega.plugin import FLAG_CLI

LAUNCH_TIMEOUT = 3600
GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
NUM_SHOTS = 5
MAX_NEW_TOKENS = 512
STOP = ["Question", "Assistant:", "<|separator|>"]
PARALLEL = (COVERED_REQUESTS, BOUNDARY_REQUESTS)

ACCURACY_MARGIN = 0.015
ACCEPT_RATIO = 0.9

TARGET_ACTIVE = re.compile(
    r"NVIDIA megakernel: GLM-5\.3-Flash target active: slots=\["
    r"'gemm_tgv', 'kda_cluster', 'moe_flash', 'oneshot_ar_mhc'\]"
)
DRAFT_ACTIVE = re.compile(
    r"NVIDIA megakernel: GLM-5\.3-Flash draft active: "
    r"eh_norm_sm103=on, row_parallel_eh_proj=on, draft_extend_row_select=on"
)
SLOT_ENGAGED = {
    name: re.compile(rf"NVIDIA megakernel: GLM-5\.3-Flash slot engaged: {name}\b")
    for name in (
        "moe_flash",
        "oneshot_ar_mhc",
        "kda_cluster",
        "gemm_tgv",
        "draft_eh_norm",
        "draft_rowselect",
    )
}
ANY_MEGAKERNEL = re.compile(r"NVIDIA megakernel:")
REFUSED_ENV = ("SGLANG_SIMULATE_ACC_LEN", SLOTS_ENV, *EAGER_TEST_SWITCHES)


def _questions():
    """The few-shot prompts and labels of SGLang's few_shot_gsm8k."""
    path = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K") or (
        download_and_cache_file(GSM8K_URL)
    )
    lines = list(read_jsonl(path))
    shots = get_few_shot_examples(lines, NUM_SHOTS)
    prompts = [shots + get_one_example(lines, i, False) for i in range(len(lines))]
    labels = [get_answer_value(line["answer"]) for line in lines]
    assert INVALID not in labels
    return prompts, labels


def _gsm8k(url: str, parallel: int) -> dict:
    """One arm's GSM8K at ``parallel`` concurrent requests."""
    prompts, labels = _questions()

    def one(prompt):
        r = requests.post(
            url + "/generate",
            json={
                "text": prompt,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "stop": STOP,
                },
            },
            timeout=1800,
        )
        r.raise_for_status()
        out = r.json()
        meta = out["meta_info"]
        return (
            get_answer_value(out["text"]),
            meta["completion_tokens"],
            meta.get("spec_verify_ct", 0),
        )

    with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
        outs = list(pool.map(one, prompts))
    correct = [pred == label for (pred, _, _), label in zip(outs, labels)]
    tokens = sum(t for _, t, _ in outs)
    verify = sum(v for _, _, v in outs)
    result = {
        "parallel": parallel,
        "correct": correct,
        "accuracy": sum(correct) / len(correct),
        "invalid": sum(pred == INVALID for pred, _, _ in outs) / len(outs),
        "accept_length": tokens / verify if verify else None,
    }
    print(
        f"glm5_next gsm8k parallel={parallel}: accuracy {result['accuracy']:.4f} "
        f"invalid {result['invalid']:.4f} accept_length {result['accept_length']}"
    )
    return result


def _accuracy_verdict(base: dict, cand: dict):
    """(passed, the verdict line) of the accuracy rule on paired results."""
    n = len(base["correct"])
    assert n == len(cand["correct"]), "the arms scored different question sets"
    lost = sum(b and not c for b, c in zip(base["correct"], cand["correct"]))
    gained = sum(c and not b for b, c in zip(base["correct"], cand["correct"]))
    diff = cand["accuracy"] - base["accuracy"]
    passed = diff >= -ACCURACY_MARGIN
    noise = math.sqrt(lost + gained) / n
    line = (
        f"glm5_next gsm8k parallel={base['parallel']} verdict "
        f"{'PASS' if passed else 'FAIL'}: baseline {base['accuracy']:.4f}, candidate "
        f"{cand['accuracy']:.4f}, difference {diff:+.4f} (paired sd {noise:.4f}; "
        f"{lost} lost, {gained} gained of {n}); rule: candidate >= baseline - "
        f"{ACCURACY_MARGIN}"
    )
    print(line)
    return passed, line


def _accept_verdict(base: dict, cand: dict):
    """(passed, the verdict line) of the acceptance rule."""
    b, c = base["accept_length"], cand["accept_length"]
    if b is None or c is None:
        line = f"glm5_next accept length parallel={base['parallel']}: not reported"
        print(line)
        return None, line
    passed = c >= ACCEPT_RATIO * b
    line = (
        f"glm5_next accept length parallel={base['parallel']} verdict "
        f"{'PASS' if passed else 'FAIL'}: baseline {b:.3f}, candidate {c:.3f} "
        f"({c / b - 1:+.2%}); rule: candidate >= {ACCEPT_RATIO} x baseline"
    )
    print(line)
    return passed, line


def _refused_env():
    return [name for name in REFUSED_ENV if os.environ.get(name) is not None]


@unittest.skipIf(URL, "launches the baseline and the candidate itself")
class TestAccuracyAgainstBaseline(CustomTestCase):
    """The baseline, then the candidate, on the same questions and settings."""

    @classmethod
    def setUpClass(cls):
        refused = _refused_env()
        if refused:
            raise RuntimeError(
                f"unset {refused}: the comparison runs the shipped configuration with "
                "real speculative acceptance"
            )
        cls.results, cls.logs = {}, {}
        for arm, flag in (("baseline", []), ("candidate", [FLAG_CLI])):
            files = tuple(
                tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")
            )
            process = popen_launch_server(
                MODEL,
                DEFAULT_URL_FOR_TEST,
                timeout=LAUNCH_TIMEOUT,
                other_args=ARGS + flag,
                env={**os.environ, **ENV},
                return_stdout_stderr=files,
            )
            try:
                cls.results[arm] = {
                    p: _gsm8k(DEFAULT_URL_FOR_TEST, p) for p in PARALLEL
                }
            finally:
                terminate_and_kill_process_tree(process)
                cls.logs[arm] = "".join(
                    Path(f.name).read_text(errors="replace") for f in files
                )
                for f in files:
                    f.close()

    def test_candidate_engages_all_slots_and_baseline_does_not(self):
        cand, base = self.logs["candidate"], self.logs["baseline"]
        self.assertRegex(cand, TARGET_ACTIVE)
        self.assertRegex(cand, DRAFT_ACTIVE)
        for name, pattern in SLOT_ENGAGED.items():
            self.assertRegex(
                cand, pattern, f"candidate did not execute glm5_next slot {name!r}"
            )
        self.assertIsNone(ANY_MEGAKERNEL.search(base), "the baseline ran the plugin")

    def test_gsm8k_within_covered_widths(self):
        self._accuracy(COVERED_REQUESTS)

    def test_gsm8k_across_width_boundaries(self):
        self._accuracy(BOUNDARY_REQUESTS)

    def test_acceptance_length(self):
        for p in PARALLEL:
            passed, line = _accept_verdict(
                self.results["baseline"][p], self.results["candidate"][p]
            )
            self.assertIsNotNone(passed, line)
            self.assertTrue(passed, line)

    def _accuracy(self, parallel):
        passed, line = _accuracy_verdict(
            self.results["baseline"][parallel], self.results["candidate"][parallel]
        )
        self.assertTrue(passed, line)


@unittest.skipUnless(URL, "scores a server that is already running")
class TestRunningServerGsm8k(CustomTestCase):
    """One arm launched elsewhere; the comparison when the baseline arm's saved
    answers are given."""

    def test_gsm8k(self):
        results = {str(p): _gsm8k(URL, p) for p in PARALLEL}
        out = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_OUT")
        if out:
            Path(out).write_text(json.dumps(results))
        baseline = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_BASELINE")
        if not baseline:
            self.skipTest(
                "scored one arm; to compare, save the baseline's answers "
                "(SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_OUT) and pass that file as "
                "SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_BASELINE when scoring the candidate"
            )
        base = json.loads(Path(baseline).read_text())
        verdicts = [_accuracy_verdict(base[k], results[k]) for k in results]
        verdicts += [_accept_verdict(base[k], results[k]) for k in results]
        failed = [line for passed, line in verdicts if passed is False]
        self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()
