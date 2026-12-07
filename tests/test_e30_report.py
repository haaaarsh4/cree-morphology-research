"""Tests for the E30 report plumbing: name parsing, series, verdict rules."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e30.e30_report as R  # noqa: E402


def run(seed, **kw):
    base = {"arm": "samds", "seed": seed, "stream": "recomb", "epochs": 2,
            "C1_bpc": 2.5, "B1_bpc": 2.4, "B2_exact_match": 0.1,
            "C2_bpc": 2.3, "A2_offset_cosine": 0.4,
            "boundary_f1_key": {"f1": 0.6, "token_f1": 0.62},
            "steps": 8000}
    base.update(kw)
    return base


class ParseTest(unittest.TestCase):
    def test_parses_arm_seed_stream_epochs(self):
        meta = R.parse_name(Path("samds_no_prop_s3_recomb_ep4.json"))
        self.assertEqual(meta, {"arm": "samds_no_prop", "seed": 3,
                                "stream": "recomb", "epochs": 4})

    def test_rejects_smoke_and_stray_files(self):
        self.assertIsNone(R.parse_name(Path("status.json")))
        self.assertIsNone(R.parse_name(Path("samds_s0_grid.json")))

    def test_rejects_non_numeric_seed(self):
        self.assertIsNone(R.parse_name(Path("samds_sx_grid_ep2.json")))


class SeriesTest(unittest.TestCase):
    def test_series_picks_the_highest_epoch_block(self):
        runs = {("samds", "recomb", 1): {0: run(0)},
                ("samds", "recomb", 2): {0: run(0, B1_bpc=2.0), 1: run(1)}}
        s = R.series(runs, "samds", "recomb", "B1_bpc")
        self.assertEqual(s, {0: 2.0, 1: 2.4})

    def test_series_drops_missing_values(self):
        runs = {("samds", "recomb", 2): {0: run(0, B1_bpc=None), 1: run(1)}}
        self.assertEqual(R.series(runs, "samds", "recomb", "B1_bpc"), {1: 2.4})

    def test_boundary_field_is_nested(self):
        runs = {("samds", "grid", 2): {0: run(0), 1: run(1)}}
        self.assertEqual(len(R.series(runs, "samds", "grid", "boundary_f1")), 2)


class EndpointTest(unittest.TestCase):
    def _runs(self, arm_vals, base_vals, field="B1_bpc", stream="recomb"):
        runs = {}
        for arm, vals in ((("samds"), arm_vals), (("bpe"), base_vals)):
            runs[(arm, stream, 2)] = {
                s: run(s, **{field: v, "B1_per_item": {}})
                for s, v in vals.items()}
        return runs

    def test_lower_is_better_and_significant_passes(self):
        spec = next(s for s in R.ENDPOINTS if s[0] == "E2")
        runs = self._runs({s: 2.0 + s * 0.001 for s in range(10)},
                          {s: 2.3 + s * 0.001 for s in range(10)})
        res = R.endpoint_result(runs, spec)
        self.assertEqual(res["delta"], -0.3)
        # A seed-level pass waits for fresh seeds before it may be called a pass.
        self.assertEqual(res["status"], "PENDING_CONFIRMATION")

    def test_wrong_direction_is_null(self):
        spec = next(s for s in R.ENDPOINTS if s[0] == "E2")
        runs = self._runs({s: 2.4 + s * 0.001 for s in range(10)},
                          {s: 2.3 + s * 0.001 for s in range(10)})
        res = R.endpoint_result(runs, spec)
        self.assertEqual(res["status"], "null")

    def test_below_floor_is_null(self):
        spec = next(s for s in R.ENDPOINTS if s[0] == "E2")
        runs = self._runs({s: 2.295 + s * 0.0001 for s in range(10)},
                          {s: 2.3 + s * 0.0001 for s in range(10)})
        res = R.endpoint_result(runs, spec)
        self.assertEqual(res["status"], "null")

    def test_missing_arm_is_pending(self):
        spec = next(s for s in R.ENDPOINTS if s[0] == "E2")
        res = R.endpoint_result({}, spec)
        self.assertEqual(res["status"], "PENDING")

    def test_holm_can_void_a_pass(self):
        r = {"id": "E2", "p": 0.06, "status": "PENDING_CONFIRMATION"}
        out = R.holm_block([r, {"id": "E1", "p": 0.001,
                                "status": "PENDING_CONFIRMATION"}])
        # Holm: the largest p keeps multiplier 1, so 0.06 stays 0.06 -> voided.
        self.assertEqual(out[0]["holm_p"], 0.06)
        self.assertEqual(out[0]["status"], "null")
        self.assertTrue(out[0]["voided_by_holm"])
        self.assertEqual(out[1]["status"], "PENDING_CONFIRMATION")


if __name__ == "__main__":
    unittest.main()
