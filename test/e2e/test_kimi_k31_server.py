# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 on GB300 TP16 (four hosts): accuracy and performance of the megakernel against
native SGLang, scored on servers launched by hand (kimi_k31_server.py).

Run each test once per arm, the baseline (native SGLang, megakernel off) and the candidate
(the same SGLang commit and arguments with --enable-nvidia-megakernel), one after the other:

    SGLANG_NVIDIA_MEGAKERNEL_E2E_URL=http://<host 0>:30000 \\
    SGLANG_NVIDIA_MEGAKERNEL_E2E_RESULTS=<dir> python -m pytest test/e2e/test_kimi_k31_server.py

The arm is read from the server (``enable_nvidia_megakernel`` in /get_server_info). Each run
records its arm's numbers in <dir>; once both arms of a test are recorded, the run prints the
comparison and its verdict, and fails on a regression. Accuracy needs real speculative
acceptance; performance may use a forced one, declared with
SGLANG_NVIDIA_MEGAKERNEL_E2E_SIMULATED_ACCEPTANCE, and the two arms must declare the same.

The comparison rules are fixed here, before any candidate is measured:
- GSM8K-200 (5 shots, greedy): the candidate's accuracy at most 0.03 below the baseline's
  (6 of 200 questions, about four standard errors at 0.99), its acceptance length at most 5 %
  below.
- Decode speed per user (one request at a time, fixed prompts, every request repeated): the
  difference counts when it exceeds twice its standard error; a slowdown beyond that fails."""

import json
import math
import statistics
import time
import unittest
from pathlib import Path

import requests
from kimi_k31_server import RESULTS, SIMULATED_ACCEPTANCE, URL
from sglang.test.few_shot_gsm8k import (
    INVALID,
    get_answer_value,
    get_few_shot_examples,
    get_one_example,
)
from sglang.utils import download_and_cache_file, read_jsonl

GSM8K_QUESTIONS, GSM8K_SHOTS, GSM8K_DROP, ACCEPT_DROP = 200, 5, 0.03, 0.05
# Decode speed: prompts of about 2K, 16K and 64K tokens (the cache layouts the verify step
# serves differ with the context), 512 new tokens each, every prompt REPEATS times
CONTEXTS, NEW_TOKENS, REPEATS = (2_000, 16_000, 64_000), 512, 5
FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "


def _server():
    info = requests.get(URL + "/get_server_info", timeout=60)
    info.raise_for_status()
    info = info.json()
    for key in ("tp_size", "speculative_algorithm"):
        if key not in info:
            raise AssertionError(f"/get_server_info has no {key}")
    return info


def _arm(info):
    return "candidate" if info.get("enable_nvidia_megakernel") else "baseline"


def _record(test, info, result):
    """Keep this arm's result; return both arms' results once both are in."""
    directory = Path(RESULTS)
    directory.mkdir(parents=True, exist_ok=True)
    arm = _arm(info)
    keys = (
        "model_path",
        "speculative_draft_model_path",
        "tp_size",
        "nnodes",
        "speculative_algorithm",
    )
    entry = {
        "arm": arm,
        "server": {k: info.get(k) for k in keys},
        "simulated_acceptance": SIMULATED_ACCEPTANCE,
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "result": result,
    }
    (directory / f"{test}-{arm}.json").write_text(json.dumps(entry, indent=1))
    print(f"{test} {arm}: {json.dumps(result)}")
    arms = {}
    for name in ("baseline", "candidate"):
        path = directory / f"{test}-{name}.json"
        if path.exists():
            arms[name] = json.loads(path.read_text())
    if len(arms) < 2:
        print(f"{test}: waiting for the other arm")
        return None
    a, b = arms["baseline"], arms["candidate"]
    if a["server"] != b["server"]:
        raise AssertionError(
            f"the arms ran different setups: {a['server']} vs {b['server']}"
        )
    if a["simulated_acceptance"] != b["simulated_acceptance"]:
        raise AssertionError("the arms declared different forced acceptance")
    return a["result"], b["result"]


@unittest.skipUnless(
    URL and RESULTS,
    "scores a running server: set SGLANG_NVIDIA_MEGAKERNEL_E2E_URL and _RESULTS",
)
class TestKimiK31Accuracy(unittest.TestCase):
    def test_gsm8k_against_native(self):
        if SIMULATED_ACCEPTANCE:
            self.skipTest("accuracy needs real speculative acceptance")
        info = _server()
        path = download_and_cache_file(
            "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
        )
        lines = list(read_jsonl(path))
        shots = get_few_shot_examples(lines, GSM8K_SHOTS)
        correct = invalid = tokens = verifies = 0
        for i in range(GSM8K_QUESTIONS):
            r = requests.post(
                URL + "/generate",
                json={
                    "text": shots + get_one_example(lines, i, False),
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 512,
                        "stop": ["Question", "Assistant:", "<|separator|>"],
                    },
                },
                timeout=600,
            )
            r.raise_for_status()
            out = r.json()
            pred = get_answer_value(out["text"])
            correct += pred == get_answer_value(lines[i]["answer"])
            invalid += pred == INVALID
            tokens += out["meta_info"]["completion_tokens"]
            verifies += out["meta_info"].get("spec_verify_ct", 0)
        result = {
            "accuracy": correct / GSM8K_QUESTIONS,
            "invalid": invalid / GSM8K_QUESTIONS,
            "accept_length": tokens / verifies if verifies else None,
        }
        both = _record("gsm8k", info, result)
        if both is None:
            return
        base, cand = both
        drop = base["accuracy"] - cand["accuracy"]
        accept = (
            (cand["accept_length"] or 0) / base["accept_length"] - 1
            if base["accept_length"]
            else 0.0
        )
        verdict = drop <= GSM8K_DROP and accept >= -ACCEPT_DROP
        print(
            f"gsm8k verdict: {'PASS' if verdict else 'FAIL'}: accuracy {base['accuracy']:.3f} -> "
            f"{cand['accuracy']:.3f} (drop {drop:+.3f}, allowed {GSM8K_DROP}); acceptance length "
            f"{base['accept_length']} -> {cand['accept_length']} ({accept:+.1%}, allowed -{ACCEPT_DROP:.0%})"
        )
        self.assertTrue(verdict)


def _decode_speed(prompt):
    """Per-user decode speed of one streamed request: tokens after the first over the time
    from the first to the last."""
    first = last = None
    count = 0
    with requests.post(
        URL + "/generate",
        json={
            "text": prompt,
            "stream": True,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": NEW_TOKENS,
                "ignore_eos": True,
            },
        },
        stream=True,
        timeout=1800,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            now = time.perf_counter()
            count = json.loads(line[5:])["meta_info"]["completion_tokens"]
            first = first if first is not None else (now, count)
            last = (now, count)
    if last is None or last[0] <= first[0]:
        raise AssertionError("the stream carried fewer than two chunks")
    return (last[1] - first[1]) / (last[0] - first[0])


@unittest.skipUnless(
    URL and RESULTS,
    "scores a running server: set SGLANG_NVIDIA_MEGAKERNEL_E2E_URL and _RESULTS",
)
class TestKimiK31Performance(unittest.TestCase):
    def test_decode_speed_against_native(self):
        info = _server()
        _decode_speed(FILLER * 50)  # warm-up, not counted
        result = {}
        for context in CONTEXTS:
            prompt = FILLER * (context // 20) + "Write a long story about the sea."
            result[str(context)] = [_decode_speed(prompt) for _ in range(REPEATS)]
        both = _record("decode", info, result)
        if both is None:
            return
        base, cand = both
        regressions = []
        for context in base:
            a, b = base[context], cand[context]
            ma, mb = statistics.mean(a), statistics.mean(b)
            se = math.sqrt(
                statistics.variance(a) / len(a) + statistics.variance(b) / len(b)
            )
            change = mb - ma
            verdict = (
                "faster"
                if change > 2 * se
                else "slower"
                if change < -2 * se
                else "within noise"
            )
            print(
                f"decode {context} tokens: {ma:.1f} -> {mb:.1f} tok/s/user ({change / ma:+.1%}, "
                f"2 x SE {2 * se:.1f}): {verdict}"
                + (
                    f"; forced acceptance {SIMULATED_ACCEPTANCE}"
                    if SIMULATED_ACCEPTANCE
                    else ""
                )
            )
            if verdict == "slower":
                regressions.append(context)
        self.assertFalse(regressions, f"slower beyond noise at {regressions} tokens")


if __name__ == "__main__":
    unittest.main()
