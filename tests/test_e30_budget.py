"""Tests for the E30 exploratory budget check (no training is run here)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_run as R  # noqa: E402
import cree_morphology.experiments.e30.e30_budget as B  # noqa: E402


class StepsTest(unittest.TestCase):
    def test_one_epoch_is_whole_batches(self):
        self.assertEqual(B.steps_for_epochs(64_361, 1), 64_361 // 16)

    def test_epochs_scale_linearly(self):
        n = 64_361
        self.assertEqual(B.steps_for_epochs(n, 2), 2 * (n // 16))
        self.assertEqual(B.steps_for_epochs(n, 4), 4 * (n // 16))

    def test_epoch_count_matches_e29_default(self):
        # E29's 4,000 steps were ~1 epoch of the grid stream; the check exists
        # because of that fact, so pin it.
        e29 = 4_000 / (64_361 // 16)
        self.assertGreater(e29, 0.98)
        self.assertLess(e29, 1.01)


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.n = 64_361
        self.jobs = B.plan(self.n, [0, 2])

    def test_eighteen_unique_jobs(self):
        key = {(j["arm"], j["seed"], j["epochs"]) for j in self.jobs}
        self.assertEqual(len(self.jobs), 18)
        self.assertEqual(len(key), 18)

    def test_both_gpus_used_and_balanced(self):
        self.assertEqual({j["gpu"] for j in self.jobs}, {0, 2})
        load = {}
        for j in self.jobs:
            load[j["gpu"]] = load.get(j["gpu"], 0.0) + j["cost_s"]
        # Greedy balance: the two predicted loads differ by less than one job.
        self.assertLess(abs(load[0] - load[2]), max(j["cost_s"] for j in self.jobs))

    def test_larger_epochs_get_more_steps(self):
        for arm in B.ARMS:
            for seed in B.SEEDS:
                by_ep = {j["epochs"]: j["steps"] for j in self.jobs
                         if j["arm"] == arm and j["seed"] == seed}
                self.assertLess(by_ep[1], by_ep[2])
                self.assertLess(by_ep[2], by_ep[4])
                self.assertEqual(by_ep[4], 4 * by_ep[1])

    def test_concurrency_is_one_job_per_gpu(self):
        # A thread per job would launch all 18 subprocesses at once and OOM a
        # shared H100; the queue must be bounded by the GPU count.
        self.assertEqual(B.worker_count([0]), 1)
        self.assertEqual(B.worker_count([0, 2]), 2)
        self.assertGreaterEqual(B.worker_count([]), 1)

    def test_tags_are_filesafe(self):
        for j in self.jobs:
            t = B.tag(j["arm"], j["seed"], j["epochs"])
            self.assertNotIn("/", t)
            self.assertTrue(t.startswith(j["arm"]))


class IsolationTest(unittest.TestCase):
    def test_output_dir_is_not_the_frozen_e29_dir(self):
        self.assertNotEqual(B.OUT, R.OUT)
        self.assertEqual(B.OUT.name, "e30_budget")

    def test_frozen_lambda_is_the_e29_value(self):
        path = ROOT / "results" / "e29_lambda.json"
        want = json.loads(path.read_text(encoding="utf-8"))["selected_lambda"]
        self.assertEqual(B.frozen_lambda(), want)


if __name__ == "__main__":
    unittest.main()
