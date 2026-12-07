"""Unit tests for the E29 held-out splits (Question B).

These assert the two properties the split exists to guarantee:

  * a held-out combination's stem and ending are each attested in training,
    and the pair itself is not;
  * a held-out stem appears nowhere in training, while its endings do.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402


class TestHeldOutSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rows = [r for r in S.load_key() if r["dialect"] == "Plains Cree"]
        cls.pairs = S.pair_rows(rows)
        cls.recomb = S.build_recomb(cls.pairs)
        cls.stemhold = S.build_stemhold(cls.pairs)

    def test_key_is_plains_only_and_parsed(self):
        self.assertEqual(len({p["word"] for p in self.pairs}), 463)
        self.assertTrue(all("|" not in p["stem"] for p in self.pairs))

    def test_combination_components_are_each_attested(self):
        S.check_recomb(self.recomb)

    def test_held_out_stem_never_in_training(self):
        S.check_stemhold(self.stemhold)

    def test_recomb_test_words_are_not_training_words_by_combination(self):
        train = {(p["stem"], p["ending"]) for p in self.recomb["train"]}
        test = {(p["stem"], p["ending"]) for p in self.recomb["test"]}
        self.assertFalse(train & test)

    def test_splits_are_deterministic(self):
        again_r = S.build_recomb(self.pairs)
        again_s = S.build_stemhold(self.pairs)
        self.assertEqual({(p["stem"], p["ending"]) for p in again_r["test"]},
                         {(p["stem"], p["ending"]) for p in self.recomb["test"]})
        self.assertEqual(again_s["held_stems"], self.stemhold["held_stems"])

    def test_splits_are_large_enough_to_report(self):
        self.assertGreaterEqual(len(self.recomb["test"]), 60)
        self.assertGreaterEqual(len(self.stemhold["test"]), 60)
        self.assertGreaterEqual(len({p["ending"] for p in self.recomb["test"]}), 40)


if __name__ == "__main__":
    unittest.main()
