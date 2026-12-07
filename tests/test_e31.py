"""E31: unit tests for the instrument, not for the results.

Fast tests run always.  The one slow test (refitting SAMDS and comparing with the
frozen E30 payload) is skipped unless E31_SLOW=1, because it takes minutes and
the same invariant is re-checked once, deliberately, by
`cree_morphology/experiments/e31/e31_tokens.py --verify`.
"""
from __future__ import annotations

import json
import os
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402
import cree_morphology.experiments.e31.e31_report as R  # noqa: E402


class TestWindows(unittest.TestCase):
    def test_every_unit_scored_once(self):
        ids = list(range(1, 401))
        chars = [1] * 400
        wins = L.windows(ids, chars)
        scored = []
        for w, c in wins:
            self.assertLessEqual(len(w), L.CTX)
            self.assertGreaterEqual(len(w), 2)
            scored.extend(w[1:])
        self.assertEqual(scored, ids[1:])
        self.assertEqual(sum(sum(c[1:]) for _w, c in wins), sum(chars[1:]))

    def test_short_sentence_is_one_window(self):
        self.assertEqual(len(L.windows([1, 2, 3], [0, 1, 1])), 1)

    def test_no_truncation_at_e30_cap(self):
        ids = [9] * 200
        wins = L.windows(ids, [1] * 200)
        self.assertEqual(sum(len(w) - 1 for w, _c in wins), 199)


class TestArms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words = sorted(L.key_gold())[:120]
        cls.extra = []
        for line in (L.DATA / "lm_train.jsonl").open(encoding="utf-8"):
            d = json.loads(line)
            cls.extra.extend(L.words_of(d["text"])[:2])
            if len(cls.extra) > 300:
                break

    def test_vocab_is_1028_for_every_arm(self):
        for arm in ("bpe", "unigram", "morfessor", "samds", "morph_bpe",
                    "samds_no_slot", "samds_no_mdl"):
            path = L.PAYLOADS[arm]
            if not path.exists():
                continue
            tok = L.Tok(arm)
            self.assertEqual(len(tok.vocab), 1028, arm)
            self.assertEqual(len(set(tok.pieces_set)), 1024, arm)

    def test_dropout_at_zero_is_the_reference(self):
        a, b = L.Tok("bpe"), L.Tok("bpe_dropout")
        for w in self.words + self.extra:
            self.assertEqual(a.pieces(w), b.pieces(w), w)

    def test_dropout_changes_something_when_on(self):
        tok = L.Tok("bpe_dropout", rng=random.Random(0))
        changed = sum(tok.pieces(w, sample=True) != L.Tok("bpe").pieces(w)
                      for w in self.words)
        self.assertGreater(changed, 0)

    def test_unigram_sampling_is_a_distribution(self):
        tok = L.Tok("unigram_sample", rng=random.Random(1))
        for w in self.words[:40]:
            parts = tok.pieces(w, sample=True)
            self.assertEqual("".join(parts), w)

    def test_morph_bpe_differs_from_bpe(self):
        if not L.PAYLOADS["morph_bpe"].exists():
            self.skipTest("morph_bpe payload not fitted yet")
        a = set(L.Tok("morph_bpe").pieces_set)
        b = set(L.Tok("bpe").pieces_set)
        self.assertEqual(len(a), 1024)
        self.assertNotEqual(a, b)

    def test_segmentation_covers_the_word(self):
        for arm in ("bpe", "unigram", "morfessor", "samds"):
            tok = L.Tok(arm)
            for w in self.words[:50]:
                self.assertEqual("".join(tok.pieces(w)), w, (arm, w))


class TestSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = L.build_docsplit()

    def test_docs_are_disjoint(self):
        train = {d["doc_id"] for d in self.split["train"]}
        test = {d["doc_id"] for d in self.split["test"]}
        self.assertEqual(train & test, set())
        self.assertEqual(self.split["audit"]["docs_in_both_after_split"], 0)

    def test_shared_documents_are_the_ones_removed(self):
        self.assertEqual(self.split["audit"]["removed_test_sentences"], 552)
        self.assertEqual(self.split["audit"]["removed_test_docs"], 18)
        self.assertEqual(len(self.split["test"]) , 1338)

    def test_folds_cover_every_key_word_once(self):
        folds = L.key_folds()
        self.assertEqual(len(folds), 5)
        flat = [w for f in folds for w in f]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), set(L.key_gold()))
        self.assertEqual(len(flat), 463)
        # Whole stems move together, so sizes are greedy-balanced rather than
        # equal to within one; the spread may not exceed the largest stem group.
        import cree_morphology.experiments.e29.e29_splits as S
        first = {}
        for p in S.pair_rows(L.key_rows()):
            first.setdefault(p["word"], p["stem"])
        biggest = max(len([w for w, s in first.items() if s == stem])
                      for stem in set(first.values()))
        sizes = [len(f) for f in folds]
        self.assertLessEqual(max(sizes) - min(sizes), biggest, sizes)

    def test_no_stem_straddles_folds(self):
        import cree_morphology.experiments.e29.e29_splits as S
        fold_of = L.fold_of()
        first = {}
        for p in S.pair_rows(L.key_rows()):
            first.setdefault(p["word"], p["stem"])
        stems = {}
        for w, stem in first.items():
            stems.setdefault(stem, set()).add(fold_of[w])
        for stem, fs in stems.items():
            self.assertEqual(len(fs), 1, stem)


class TestStatistics(unittest.TestCase):
    def test_holm_uses_the_fixed_family_size(self):
        p = {"E1": 0.01, "E2": 0.02}
        adj = R.holm_fixed(p, 16)
        self.assertAlmostEqual(adj["E1"], 0.16, places=6)
        self.assertAlmostEqual(adj["E2"], 0.30, places=6)

    def test_holm_is_monotone(self):
        p = {"a": 0.001, "b": 0.04, "c": 0.03}
        adj = R.holm_fixed(p, 3)
        self.assertLessEqual(adj["a"], adj["c"])
        self.assertLessEqual(adj["c"], adj["b"])

    def test_paired_t_matches_known_value(self):
        self.assertAlmostEqual(R._t_p(2.262, 9), 0.05, places=4)
        self.assertAlmostEqual(R._t_p(0.0, 9), 1.0, places=6)

    def test_na_slots_keep_the_family_size(self):
        """A missing p-value must not shrink m: that is the whole point."""
        p = {"E1": 0.01}
        self.assertAlmostEqual(R.holm_fixed(p, 16)["E1"], 0.16, places=6)


class TestSignDiscipline(unittest.TestCase):
    def test_lower_better_flips_only_for_the_verdict(self):
        rec = {"delta": -0.05, "better": "lower"}
        signed = -rec["delta"] if rec["better"] == "lower" else rec["delta"]
        self.assertGreater(signed, 0)

    def test_report_has_no_oriented_column(self):
        md = ROOT / "docs" / "E31_EXPLORATION_REPORT.md"
        if not md.exists():
            self.skipTest("report not generated yet")
        text = md.read_text(encoding="utf-8")
        self.assertNotIn("oriented:", text)
        self.assertIn("Δ = `arm − base`", text)


class TestAudit(unittest.TestCase):
    def test_e30_numbers_survive_the_label_fix(self):
        """The label edit must not have touched a single numeric cell."""
        summary = json.loads((L.RES / "e30_exploration_summary.json")
                             .read_text(encoding="utf-8"))
        by_id = {r["id"]: r for r in summary["endpoints"]}
        md = (ROOT / "docs" / "E30_EXPLORATION_REPORT.md").read_text(encoding="utf-8")
        for eid, rec in by_id.items():
            row = [ln for ln in md.splitlines()
                   if ln.startswith(f"| {eid} |")]
            self.assertTrue(row, eid)
            cells = [c.strip() for c in row[0].strip().strip("|").split("|")]
            self.assertAlmostEqual(float(cells[2]), rec["delta_oriented"], places=4)

    def test_audit_classes_are_reproducible(self):
        path = L.RES / "e31_sign_audit.json"
        if not path.exists():
            self.skipTest("audit not run yet")
        d = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(d["counts"].get("header_wrong"), 5)
        self.assertEqual(d["counts"].get("values_inverted", 0), 0)


class TestSlowSamdsReproduction(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("E31_SLOW"), "set E31_SLOW=1 to run")
    def test_refit_reproduces_the_frozen_payload(self):
        import cree_morphology.experiments.e30.e30_samds as SAMDS
        typed = SAMDS.read_types(L.DATA / "lm_train.jsonl")
        fresh = SAMDS.fit(typed, ablate="none")
        frozen = json.loads((L.RES / "e30_tokenizers" / "samds.json")
                            .read_text(encoding="utf-8"))
        self.assertEqual(set(fresh["pieces"]), set(frozen["pieces"]))


if __name__ == "__main__":
    unittest.main()
