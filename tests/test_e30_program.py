"""Tests for the E30 exploration driver and the mechanical budget rule."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e30.e30_budget_decide as D  # noqa: E402
import cree_morphology.experiments.e30.e30_program as P  # noqa: E402


class JobListTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prereg = Path(self.tmp.name) / "prereg.md"
        self.prereg.write_text("**Frozen budget:** 2 epochs\n", encoding="utf-8")
        self._old = P.PREREG
        P.PREREG = self.prereg
        self.addCleanup(setattr, P, "PREREG", self._old)

    def test_budget_is_read_from_the_prereg(self):
        self.assertEqual(P.epochs(), 2)

    def test_job_count_matches_the_frozen_design(self):
        jobs = P.jobs_for(P.EXPLORE)
        # 10 seeds x (3 streams x 5 primary + 2 secondary on grid)
        self.assertEqual(len(jobs), 10 * (3 * 5 + 2))

    def test_every_job_is_unique(self):
        jobs = P.jobs_for(P.EXPLORE)
        tags = {P.tag({**j}) for j in jobs}
        self.assertEqual(len(tags), len(jobs))

    def test_primary_arms_cover_all_three_streams(self):
        jobs = P.jobs_for(P.EXPLORE)
        seen = {(j["arm"], j["stream"]) for j in jobs}
        for arm in P.PRIMARY:
            for stream in P.STREAMS:
                self.assertIn((arm, stream), seen)

    def test_secondary_arms_are_grid_only(self):
        jobs = P.jobs_for(P.EXPLORE)
        for j in jobs:
            if j["arm"] in P.SECONDARY:
                self.assertEqual(j["stream"], "grid")

    def test_exploration_never_contains_fresh_seeds(self):
        jobs = P.jobs_for(P.EXPLORE)
        self.assertEqual({j["seed"] for j in jobs}, set(range(10)))

    def test_plan_pins_every_job_to_a_gpu(self):
        jobs = P.plan(P.jobs_for(P.EXPLORE), [0, 2])
        self.assertTrue(all(j["gpu"] in (0, 2) for j in jobs))

    def test_mode_has_no_budget_yet_is_not_runnable(self):
        self.prereg.write_text("**Frozen budget:** PENDING_DEV_CHECK epochs\n",
                               encoding="utf-8")
        with self.assertRaises(SystemExit):
            P.epochs()


def means(bpe, e29):
    out = {}
    for a, vals in (("bpe", bpe), ("e29_r5", e29)):
        for e, v in zip((1, 2, 4), vals):
            out[(a, e)] = {"n": 3, "mean": v, "sd": 0.01, "seeds": [0, 1, 2]}
    return out


class BudgetRuleTest(unittest.TestCase):
    def test_stable_at_one_epoch(self):
        d = D.decide(means([2.70, 2.699, 2.60], [2.54, 2.541, 2.45]))
        self.assertEqual(d["chosen_epochs"], 1)

    def test_stable_only_at_two(self):
        d = D.decide(means([2.80, 2.70, 2.699], [2.60, 2.54, 2.541]))
        self.assertEqual(d["chosen_epochs"], 2)

    def test_never_stable_gives_four(self):
        d = D.decide(means([2.80, 2.60, 2.40], [2.70, 2.50, 2.30]))
        self.assertEqual(d["chosen_epochs"], 4)

    def test_missing_runs_pend(self):
        m = means([2.8, 2.7, 2.6], [2.7, 2.6, 2.5])
        del m[("e29_r5", 4)]
        self.assertEqual(D.decide(m)["status"], "PENDING")

    def test_gap_is_reported_per_epoch(self):
        d = D.decide(means([2.80, 2.70, 2.60], [2.60, 2.50, 2.40]))
        self.assertEqual(d["gap_dev_bpc"], {"1": -0.2, "2": -0.2, "4": -0.2})


if __name__ == "__main__":
    unittest.main()
