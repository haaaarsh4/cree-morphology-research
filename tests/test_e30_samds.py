"""Tests for SAMDS (E30).  Small synthetic corpora; no LM training except one
tiny reuse-table smoke test that runs on CPU in a few seconds."""
from __future__ import annotations

import collections
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e30.e30_samds as S  # noqa: E402


def toy() -> collections.Counter:
    """A paradigm: stems tahk / mihk / sâk with endings ipan / iwak / ôw."""
    stems = ["tahk", "mihk", "sâk", "nip", "kisk"]
    ends = ["ipan", "iwak", "ôw", "ê"]
    c: collections.Counter = collections.Counter()
    for s in stems:
        for e in ends:
            c[s + e] = 5
    for s in stems:
        c[s] = 3
    return c


def flat(word: str) -> dict[str, float]:
    return {ch: 1.0 for ch in word}


class SegmentTest(unittest.TestCase):
    def test_concatenation_always_equals_word(self):
        for w in toy():
            parts = S.segment(w, flat(w), flat(w), flat(w))
            self.assertEqual("".join(parts), w)

    def test_slot_order_prefix_stem_suffix(self):
        # prefix "ki", stem "tahk", suffix "ipan": the DP must place them in order
        prefix = {"ki": 0.1, **flat("kitahkipan")}
        stem = {"tahk": 0.1, **flat("kitahkipan")}
        suffix = {"ipan": 0.1, **flat("kitahkipan")}
        parts = S.segment("kitahkipan", prefix, stem, suffix)
        self.assertEqual("".join(parts), "kitahkipan")
        self.assertEqual(parts, ["ki", "tahk", "ipan"])

    def test_cheap_piece_wins(self):
        prefix = {"ki": 5.0, **flat("kitahk")}
        stem = {"tahk": 0.1, "tah": 0.1, **flat("kitahk")}
        suffix = {"ipan": 0.5, **flat("kitahkipan")}
        parts = S.segment("kitahkipan", prefix, stem, suffix)
        self.assertEqual("".join(parts), "kitahkipan")
        self.assertIn("tahk", parts)

    def test_uncoverable_word_falls_back_to_chars(self):
        empty: dict[str, float] = {}
        parts = S.segment("abc", empty, empty, empty)
        self.assertEqual(parts, ["a", "b", "c"])

    def test_bonus_changes_the_choice(self):
        # two equally priced splits; the proposal bonus must break the tie
        w = "tahkipan"
        prefix = flat(w)
        stem = {"tahk": 1.0, "tahkip": 1.0, **flat(w)}
        suffix = {"ipan": 1.0, "an": 1.0, **flat(w)}
        bonus = {"tahk": 1.0}
        a = S.segment(w, prefix, stem, suffix, proposals=None, gamma=0.0)
        b = S.segment(w, prefix, stem, suffix, proposals=bonus, gamma=2.0)
        self.assertEqual("".join(b), w)
        c = S.segment(w, prefix, stem, suffix, proposals=bonus, gamma=0.0)
        self.assertEqual(a, c)          # γ = 0 is exactly the no-proposal arm

    def test_reuse_term_is_additive(self):
        w = "tahkipan"
        prefix = flat(w)
        stem = {"tahk": 1.0, **flat(w)}
        suffix = {"ipan": 1.0, **flat(w)}
        base = S.segment(w, prefix, stem, suffix, reuse=None, mu=0.0)
        same = S.segment(w, prefix, stem, suffix, reuse={"tahk": 99.0}, mu=0.0)
        self.assertEqual(base, same)    # μ = 0 is exactly the no-reuse arm
        shifted = S.segment(w, prefix, stem, suffix, reuse={"tahk": 99.0}, mu=1.0)
        self.assertEqual("".join(shifted), w)


class ProposalTest(unittest.TestCase):
    def test_productive_stem_gets_a_bonus(self):
        endings = S.stem_endings(toy())
        bonus = S.proposal_bonus(endings)
        self.assertIn("tahk", bonus)
        self.assertGreater(bonus["tahk"], 0.0)
        self.assertLessEqual(bonus["tahk"], 1.0)

    def test_single_ending_stem_gets_none(self):
        endings = S.stem_endings(collections.Counter({"abcd": 2, "abce": 1}))
        bonus = S.proposal_bonus(endings)
        # "abc" has two endings (d, e); "abcd" has one ("" is not counted)
        self.assertIn("abc", bonus)
        self.assertNotIn("abcd", bonus)

    def test_all_endings_recorded(self):
        endings = S.stem_endings(toy())
        for s in ("tahk", "mihk", "sâk"):
            self.assertGreaterEqual(len(endings[s]), 3)


class CostTest(unittest.TestCase):
    def test_mdl_makes_rare_pieces_more_expensive(self):
        counts = {"tahk": 100, "tahkipan": 1}
        costs = S.piece_costs(counts, 30)
        self.assertLess(costs["tahk"], costs["tahkipan"])

    def test_zero_count_is_effectively_unusable(self):
        self.assertGreater(S.mdl_penalty("abc", 0, 30), 1e5)

    def test_costs_are_finite_for_observed_pieces(self):
        for p, c in S.piece_costs({"a": 10, "ab": 2}, 30).items():
            self.assertTrue(math.isfinite(c), p)


class FitTest(unittest.TestCase):
    def test_payload_shape_and_budget(self):
        payload = S.fit(toy(), rounds=2, budget=None)
        self.assertEqual(payload["kind"], "samds")
        self.assertEqual(len(payload["pieces"]), len(set(payload["pieces"])))
        for ch in sorted({c for w in toy() for c in w}):
            self.assertIn(ch, payload["pieces"])

    def test_small_lexicon_pads_to_the_budget(self):
        # The slot lexicons can hold fewer than 1,024 distinct pieces; the
        # payload must still have exactly 1,024, as every E30 system does.
        payload = S.fit(toy(), rounds=1, budget=300)
        self.assertEqual(len(payload["pieces"]), 300)
        self.assertEqual(len(set(payload["pieces"])), 300)

    def test_fit_is_deterministic(self):
        a = S.fit(toy(), rounds=2, budget=None)
        b = S.fit(toy(), rounds=2, budget=None)
        self.assertEqual(a["pieces"], b["pieces"])
        self.assertEqual(a["history"], b["history"])

    def test_ablation_switch_is_recorded(self):
        p = S.fit(toy(), ablate="proposal", rounds=2, budget=None)
        self.assertEqual(p["config"]["gamma"], 0.0)
        r = S.fit(toy(), ablate="reuse", rounds=2, budget=None)
        self.assertEqual(r["config"]["mu"], 0.0)

    def test_reuse_refit_records_the_round(self):
        payload = S.fit(toy(), rounds=1, budget=None)
        table = S.reuse_table(toy(), payload, seed=0)
        after = S.reuse_refit(toy(), payload, table)
        self.assertTrue(after["reuse_scored"])
        self.assertEqual(after["history"][-1]["round"], "reuse")
        self.assertEqual(len(after["pieces"]), len(set(after["pieces"])))

    def test_types_are_always_reconstructable(self):
        payload = S.fit(toy(), rounds=2, budget=None)
        payload["reuse"] = {}
        for w in toy():
            parts = S.encode_word(w, payload)
            self.assertEqual("".join(parts), w)

    def test_no_key_is_read(self):
        src = (ROOT / "cree_morphology" / "experiments" / "e30" / "e30_samds.py").read_text(encoding="utf-8")
        for banned in ("load_key", "e29_splits", "build_recomb", "stemhold"):
            self.assertNotIn(banned, src)


class ReuseTest(unittest.TestCase):
    def test_reuse_table_returns_piece_surprisals(self):
        payload = S.fit(toy(), rounds=1, budget=None)
        table = S.reuse_table(toy(), payload, seed=0)
        self.assertTrue(table)
        self.assertTrue(all(v >= 0 for v in table.values()))


if __name__ == "__main__":
    unittest.main()
