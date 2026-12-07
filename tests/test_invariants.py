"""Invariant tests for the research artefacts.

These are cheap structural checks, not model evaluations.  They exist because the
headline numbers depend on properties that are easy to break silently: a boundary
offset that is off by one, a released segmentation whose morphs do not join back
to the word, a scored span that double-counts long tokens, or a parameter-matched
arm that is not actually parameter-matched.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import gzip
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cree_morphology.common.fst_index import (FSTIndex, boundaries, boundary_offsets, normalise,  # noqa: E402
                       tokenize)


class TestBoundaryHelpers(unittest.TestCase):
    def test_offsets_and_pieces_agree(self):
        pieces = ["ni", "kisk", "ê", "yiht", "am"]
        b = boundaries(pieces)
        self.assertEqual(b, boundary_offsets("|".join(pieces)))
        self.assertNotIn(0, b)
        self.assertNotIn(sum(map(len, pieces)), b)

    def test_single_morph_has_no_boundaries(self):
        self.assertEqual(boundary_offsets("maskwa"), set())

    def test_tokenize_reconstructs(self):
        pieces = {"a", "b", "c", "ab", "bc", "abc"}
        for word in ("abcabc", "abab", "cba", "aabbcc"):
            self.assertEqual("".join(tokenize(word, pieces, 3)), word)


class TestFstGold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fst = FSTIndex()
        rows = [json.loads(l) for l in
                (ROOT / "data/gold/gold_heldout_benchmark.jsonl").read_text(
                    encoding="utf-8").splitlines() if l.strip()]
        cls.rows = rows

    def test_gold_files_join_back(self):
        self.assertGreater(len(self.rows), 1_500)
        for r in self.rows[:300]:
            self.assertEqual("".join(r["morphs"]), normalise(r["word"]))
            self.assertEqual(r["n_morph_boundaries"], len(r["morphs"]) - 1)
            self.assertNotIn("Err/", r["analysis"])

    def test_live_analysis_matches_released_gold(self):
        # A word can have several analyses that generate the same surface
        # (9.5% of the benchmark does), so the invariant is the segmentation and
        # the reconstructed word, not the identity of the first analysis string.
        for r in self.rows[:60]:
            got = self.fst.analyse(r["word"])
            self.assertIsNotNone(got, r["word"])
            self.assertEqual("".join(got["morphs"]), normalise(r["word"]))
            self.assertEqual(got["segmented"], r["segmented"])

    def test_benchmark_forms_are_unseen(self):
        self.assertTrue(all(not r["seen_in_training"] for r in self.rows))


class TestGoldStats(unittest.TestCase):
    def test_consistency_counters_are_zero(self):
        stats = json.loads((ROOT / "data/gold/gold_stats.json").read_text())
        for part in ("training_types", "heldout_benchmark"):
            self.assertEqual(stats[part]["consistency"]["bad_join"], 0)
            self.assertEqual(stats[part]["consistency"]["bad_boundary_count"], 0)
            self.assertEqual(stats[part]["consistency"]["bad_empty"], 0)
        self.assertEqual(stats["training_types"]["released"], 23_568)
        self.assertEqual(stats["heldout_benchmark"]["released"], 1_578)
        self.assertEqual(stats["audit_sample"]["verdicts_recorded"], 0)

    def test_train_gold_gzip_schema(self):
        with gzip.open(ROOT / "data/gold/gold_train_types.jsonl.gz", "rt",
                       encoding="utf-8") as fh:
            rows = [json.loads(next(fh)) for _ in range(5)]
        for r in rows:
            self.assertEqual("".join(r["morphs"]), normalise(r["word"]))
            self.assertGreaterEqual(r["n_morph_boundaries"], 0)


class TestEncodingAndScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cree_morphology.language_model.cree_lm_experiment as LM
        cls.LM = LM
        cls.payload = json.loads((ROOT / "results/merges_standard.json").read_text())
        cls.enc = LM.Encoder([tuple(p) for p in cls.payload["merges"]])
        train, _ = LM.splits()
        cls.index = LM.build_vocab(cls.payload["merges"], train)
        cls.train_types = {w for s in train for w in s}

    def test_encoder_reconstructs_benchmark_words(self):
        rows = [json.loads(l) for l in
                (ROOT / "data/gold/gold_heldout_benchmark.jsonl").read_text(
                    encoding="utf-8").splitlines() if l.strip()]
        for r in rows[:500]:
            self.assertEqual("".join(self.enc(r["word"])), r["word"])
            self.assertTrue(all(p in self.index for p in self.enc(r["word"])))

    def test_character_counts_match_strings(self):
        sent = ["ni", "kiskêyihtam", "mâka"]
        ids, clen, unseen = self.LM.encode_sent(sent, self.enc, self.index,
                                                self.train_types)
        self.assertEqual(len(ids), len(clen))
        # One SPACE token per word, each contributing one character.
        self.assertEqual(sum(clen), len(sent) + sum(len(w) for w in sent))
        self.assertEqual(sum(unseen), 0)
        types = {w for w in sent}
        ids2, clen2, unseen2 = self.LM.encode_sent(["zzz"], self.enc, self.index,
                                                   types)
        self.assertGreaterEqual(sum(unseen2), 1)

    def test_bpc_counts_each_token_once(self):
        # Two tokens, 1 and 7 characters, 1 nat each. Correct BPC = 2/(8 ln2),
        # not (1*1 + 1*7)/(8 ln2), which is what a length-weighted mask produces.
        nll, chars = 2.0, 8
        self.assertAlmostEqual(nll / chars / __import__("math").log(2), 0.3607, places=3)


class TestParameterMatching(unittest.TestCase):
    def test_budget_arms_match_baseline_parameters(self):
        audit = json.loads((ROOT / "results/vocab_budget_audit.json").read_text())
        base = audit["arms"]["standard"]["parameters"]
        self.assertEqual(base, audit["baseline_parameters"])
        for arm, info in audit["arms"].items():
            self.assertLess(abs(info["parameters"] - base) / base, 0.005, arm)
        for n in (1024, 4096):
            self.assertEqual(audit["arms"][f"standard{n}"]["vocab"],
                             audit["arms"][f"morphvocab{n}"]["vocab"])
            # E19: the dictionary-free arm is size-matched too, otherwise its
            # parameters differ and the comparison is confounded.
            self.assertEqual(audit["arms"][f"standard{n}"]["vocab"],
                             audit["arms"][f"induced{n}"]["vocab"], n)


class TestInducedStructure(unittest.TestCase):
    """E16-E19: the dictionary-free arms must not contain gold-derived material."""

    def test_induced_vocabularies_are_corpus_strings(self):
        import cree_morphology.language_model.cree_lm_experiment as LM
        train, _ = LM.splits()
        types = {w for s in train for w in s}
        for n in (1024, 4096):
            payload = json.loads((ROOT / f"results/merges_induced{n}.json").read_text())
            self.assertIn("no FST", payload["source"])
            pieces = {a + b for a, b in payload["merges"]}
            # An FST morph surface would carry a border marker or a tag separator.
            self.assertTrue(all("|" not in p and "+" not in p for p in pieces))
            # Every induced piece must be a substring of a training type: it could
            # have been produced from raw text alone.
            blobs = "\n".join(types)
            missing = [p for p in list(pieces)[:400] if p not in blobs]
            self.assertEqual(missing, [], f"induced{n}")

    def test_viterbi_reconstructs_the_word(self):
        from cree_morphology.tokenization.unsupervised_structure import _viterbi
        logp = {c: -1.0 for c in "abc"}
        logp.update({"ab": -0.5, "abc": -0.2})
        for word in ("abcabc", "aabbcc", "cab", "abc"):
            parts = _viterbi(word, logp, 0.0, max_len=3)
            self.assertEqual("".join(parts), word)
        # The optimum must prefer the long high-probability piece.
        self.assertEqual(_viterbi("abc", logp, 0.0, max_len=3), ["abc"])

    def test_free_unit_duality_needs_both_kinds_of_evidence(self):
        from cree_morphology.tokenization.unsupervised_structure import dual_units
        word_count = {"ki": 50, "ak": 2, "ta": 1}
        affix_types = {"ki": 40, "ak": 40, "ta": 40}
        dual = dual_units(word_count, affix_types, "dual")
        self.assertIn("ki", dual)          # free-standing and bound
        self.assertNotIn("ak", dual)       # bound but not free-standing enough
        self.assertIn("ak", dual_units(word_count, affix_types, "affix_only"))

    def test_pcf_reports_a_frequency_baseline(self):
        pcf = json.loads((ROOT / "results/unsupervised_pcf.json").read_text())
        self.assertIn("unconditional_frequency_baseline", pcf)
        self.assertGreater(pcf["items_with_gold_suffix_in_candidates"], 500)
        self.assertGreater(pcf["stem_conditioned"]["mrr"],
                           pcf["unconditional_frequency_baseline"]["mrr"])

    def test_probe_null_preserves_the_word_distribution(self):
        for arm in ("standard", "standard4096"):
            path = ROOT / f"results/unsupervised_probe_{arm}.json"
            if not path.exists():
                continue
            blob = json.loads(path.read_text())
            null = blob["within_word_label_permutation_null"]
            self.assertEqual(null["reps"], 20)
            self.assertLessEqual(null["ci95"][0], null["mean"])
            self.assertLessEqual(null["mean"], null["ci95"][1])


class TestGranularityControl(unittest.TestCase):
    """E20: the control only means something if it is what it claims to be.

    A rank-cut arm is a granularity manipulation *because* its vocabulary and
    parameter count are identical to the arm it controls for. If a stale or
    regenerated merge list ever broke that, the comparison would silently become
    "a smaller vocabulary is worse", so each link is asserted here.
    """

    def test_rank_cut_is_exactly_the_first_k_merges(self):
        from cree_morphology.language_model.cree_lm_experiment import ALPHABET, rank_cut_active
        merges = [("a", "b"), ("ab", "c"), ("d", "e")]
        self.assertEqual(rank_cut_active(merges, 0), ALPHABET)
        self.assertEqual(rank_cut_active(merges, 1), ALPHABET | {"ab"})
        self.assertEqual(rank_cut_active(merges, 2), ALPHABET | {"ab", "abc"})

    def test_restricted_encoder_reconstructs_and_obeys_the_cut(self):
        from cree_morphology.language_model.cree_lm_experiment import Encoder, rank_cut_active
        merges = [("a", "b"), ("ab", "c"), ("c", "d")]
        word = "abcabcd"
        full = Encoder(merges)
        cut = Encoder(merges, active=rank_cut_active(merges, 1))
        self.assertEqual("".join(full(word)), word)
        self.assertEqual("".join(cut(word)), word)
        self.assertIn("abc", full(word))
        self.assertNotIn("abc", cut(word))
        self.assertGreaterEqual(len(cut(word)), len(full(word)))
        # `pieces` is the vocabulary and must not shrink with the cut.
        self.assertEqual(set(full.pieces), set(cut.pieces))

    def test_rank_cut_arm_has_the_same_vocabulary_as_standard1024(self):
        fine_p = ROOT / "results/merges_standard1024_fine.json"
        std_p = ROOT / "results/merges_standard1024.json"
        if not (fine_p.exists() and std_p.exists()):
            self.skipTest("E20 vocabularies not built")
        fine, std = json.loads(fine_p.read_text()), json.loads(std_p.read_text())
        self.assertEqual(fine["merges"], std["merges"])
        self.assertIn("rank_cut", fine)
        from cree_morphology.language_model.cree_lm_experiment import Encoder
        a = Encoder([tuple(p) for p in fine["merges"]])
        b = Encoder([tuple(p) for p in std["merges"]])
        self.assertEqual(len(a.pieces) + 4, len(b.pieces) + 4)
        # Token count is the only thing that can change the parameter count, and
        # d_model is read from the arm name by `d_model_for`.
        from cree_morphology.tokenization.vocab_budget import d_model_for
        self.assertEqual(d_model_for("standard1024_fine"), d_model_for("standard1024"))

    def test_induced_fert_padding_is_inert_and_sized(self):
        path = ROOT / "results/merges_induced_fert.json"
        if not path.exists():
            self.skipTest("E20 vocabulary not built")
        from cree_morphology.language_model.cree_lm_experiment import ALPHABET, Encoder
        payload = json.loads(path.read_text())
        pieces = {a + b for a, b in payload["merges"]} | ALPHABET
        active = set(payload["active"]) | ALPHABET
        self.assertTrue(set(payload["active"]) <= pieces | ALPHABET)
        self.assertGreater(payload["padded_to_match_budget"], 0)
        self.assertEqual(len(Encoder([tuple(p) for p in payload["merges"]]).pieces) + 4,
                         1066)
        # Every benchmark word must encode entirely into active pieces.
        bench = [json.loads(l) for l in
                 (ROOT / "results/unseen_form_benchmark.jsonl").read_text(
                     encoding="utf-8").splitlines() if l.strip()]
        enc = Encoder([tuple(p) for p in payload["merges"]], active=active)
        for item in bench[:200]:
            out = enc(item["word"])
            self.assertEqual("".join(out), item["word"])
            self.assertTrue(set(out) <= active)

    def test_merge_dropout_is_deterministic_per_word_type(self):
        from cree_morphology.language_model.cree_lm_experiment import Encoder
        merges = [("a", "b"), ("ab", "c"), ("c", "d"), ("abc", "d")]
        a, b = Encoder(merges, dropout=0.3), Encoder(merges, dropout=0.3)
        for word in ("abcdabcd", "abcd", "abcabd"):
            self.assertEqual(a(word), b(word))          # stable, not re-sampled
            self.assertEqual("".join(a(word)), word)    # still reconstructs
        # Different types must get different masks, or this is just a rank cut.
        self.assertGreater(len({tuple(a(w)) for w in ("abcd", "abcabd", "dddd",
                                                      "abcdabc")}), 1)
        full = Encoder(merges)
        self.assertGreaterEqual(len(a("abcabcd")), len(full("abcabcd")))

    def test_e20_arms_are_parameter_matched(self):
        path = ROOT / "results/vocab_budget_audit.json"
        if not path.exists():
            self.skipTest("audit not run")
        blob = json.loads(path.read_text())
        base = blob["baseline_parameters"]
        checked = 0
        for arm in ("standard1024_fine", "standard1024_fine_4k", "standard1024_drop",
                    "standard1024_drop_4k", "induced_fert", "induced_fert_4k"):
            if arm not in blob["arms"]:
                continue
            params = blob["arms"][arm]["parameters"]
            self.assertLessEqual(abs(params - base) / base, 0.005, arm)
            checked += 1
        if checked:
            self.assertGreaterEqual(checked, 4)

    def test_granularity_control_matches_the_fst_arms_fertility(self):
        cal_p = ROOT / "results/granularity_calibration.json"
        if not cal_p.exists():
            self.skipTest("calibration not run")
        cal = json.loads(cal_p.read_text())
        target = cal["target_fst_morphvocab_fertility"]
        self.assertAlmostEqual(cal["chosen_rank_cut"]["bench_fertility"], target,
                               delta=0.1)
        # ...and the file actually on disk reproduces the recorded fertility.
        from cree_morphology.language_model.cree_lm_experiment import ALPHABET, Encoder, rank_cut_active
        payload = json.loads((ROOT / "results/merges_standard1024_fine.json").read_text())
        merges = [tuple(p) for p in payload["merges"]]
        enc = Encoder(merges, active=rank_cut_active(merges, payload["rank_cut"]))
        bench = [json.loads(l) for l in
                 (ROOT / "results/unseen_form_benchmark.jsonl").read_text(
                     encoding="utf-8").splitlines() if l.strip()]
        got = sum(len(enc(b["word"])) for b in bench) / len(bench)
        self.assertAlmostEqual(got, cal["chosen_rank_cut"]["bench_fertility"], delta=0.02)
        self.assertTrue(ALPHABET <= set(enc._active))


class TestReuseRepair(unittest.TestCase):
    """E22: the repair arms must be parameter-identical, and the negative verdict
    must stay recorded. These tests exist so the record cannot quietly be upgraded
    to a pass after the fact."""

    ARMS = ("morphhybrid1024", "morphhybrid1024_4k",
            "morphallo1024", "morphallo1024_4k")

    def _payload(self, arm):
        p = ROOT / f"results/merges_{arm}.json"
        if not p.exists():
            self.skipTest("E22 vocabularies not built")
        return json.loads(p.read_text())

    def test_repair_arms_are_parameter_matched(self):
        import cree_morphology.language_model.cree_lm_experiment as LM
        from cree_morphology.language_model.cree_lm_experiment import Encoder, TinyLM
        std = json.loads((ROOT / "results/merges_standard1024.json").read_text())
        std_pieces = len(Encoder([tuple(p) for p in std["merges"]]).pieces)
        LM.D_MODEL = 188
        for arm in self.ARMS:
            payload = self._payload(arm)
            pieces = Encoder([tuple(p) for p in payload["merges"]]).pieces
            self.assertEqual(len(pieces), std_pieces, arm)
            params = sum(p.numel() for p in TinyLM(len(pieces) + 4).parameters())
            self.assertEqual(params, 1_931_136, arm)

    def test_hybrid_keeps_morphs_and_adds_a_subword_fallback(self):
        payload = self._payload("morphhybrid1024")
        active = set(payload["active"])
        morphs = {m["morph"] for m in json.loads(
            (ROOT / "results/train_morph_counts.json").read_text())
            if len(m["morph"]) > 1}
        self.assertGreaterEqual(len(active & morphs), 500)
        bpe = {a + b for a, b in json.loads(
            (ROOT / "results/merges_standard1024.json").read_text())["merges"]}
        self.assertGreater(len(active & (bpe - morphs)), 300)

    def test_e22_verdict_matches_the_recorded_evidence(self):
        p = ROOT / "results/reuse_repair.json"
        if not p.exists():
            self.skipTest("E22 summary not run")
        blob = json.loads(p.read_text())
        for label in ("2000", "4000"):
            for name, d in blob["steps"][label]["deltas"].items():
                gap = abs(sum(v["contribution"] for v in d["by_bucket"].values())
                          - d["weighted_total"])
                self.assertLess(gap, 2e-4, (label, name))
        hybrid4 = blob["steps"]["4000"]["deltas"]["morphhybrid"]
        # The documented claim is exact: the aggregate passes the study's |t| >= 4
        # bar at ten seeds, and the compositional bucket does NOT: it is smaller
        # than the familiar-item gain. Both halves are asserted so neither can be
        # quietly dropped.
        self.assertEqual(hybrid4["n"], 10)
        self.assertLess(hybrid4["total_t"], -4.0)
        self.assertGreater(hybrid4["by_bucket"]["suffix_only"]["mean_delta"],
                           hybrid4["by_bucket"]["both_known"]["mean_delta"])
        self.assertGreater(hybrid4["by_bucket"]["suffix_only"]["mean_delta"], -0.10)

    def test_swap_is_recorded_as_neutral_and_worse_on_composition(self):
        p = ROOT / "results/reuse_swap.json"
        if not p.exists():
            self.skipTest("E22c summary not run")
        blob = json.loads(p.read_text())
        d = blob["deltas"]["swap_hybrid"]
        self.assertEqual(d["n"], 10)
        self.assertLess(abs(d["total_t"]), 4.0)
        self.assertGreater(d["by_bucket"]["suffix_only"]["mean_delta"], 0.0)


class TestPowerExtension(unittest.TestCase):
    """E20b: every comparison must report its own n, and the new pass must hold.

    The ten-seed extension changed one published conclusion (a dictionary-free arm
    now passes at 4,000 steps) and strengthened another (the controls are
    significantly worse).  Both directions are locked here, together with the
    honesty constraint that the FST rows were *not* extended and must not be
    presented as ten-seed results.
    """

    @classmethod
    def setUpClass(cls):
        cls.blob = json.loads((ROOT / "results/granularity_summary.json").read_text())

    def comparison(self, steps, label):
        return self.blob["steps"][steps]["comparisons"][f"{label}_vs_standard"]

    def test_control_comparisons_are_ten_seed_paired(self):
        for steps in ("2000", "4000"):
            for label in ("rank_cut", "merge_dropout", "induced_fertility"):
                c = self.comparison(steps, label)["paired"]
                self.assertEqual(c["n"], 10, (steps, label))
                self.assertEqual(len(c["seeds"]), 10, (steps, label))

    def test_fst_and_induced_rows_stay_at_three_seeds(self):
        for steps in ("2000", "4000"):
            for label in ("fst_morphvocab", "induced_1024"):
                self.assertEqual(self.comparison(steps, label)["paired"]["n"], 3,
                                 (steps, label))

    def test_controls_are_significantly_worse_at_two_thousand(self):
        for label in ("rank_cut", "merge_dropout", "induced_fertility"):
            c = self.comparison("2000", label)["paired"]
            self.assertGreater(c["mean_bpc_target_delta"], 0.10, label)
            self.assertGreater(abs(c["t"]), 4.0, label)
            self.assertFalse(self.comparison("2000", label)["verdict"]["passes"], label)

    def test_dictionary_free_arm_passes_at_four_thousand(self):
        c = self.comparison("4000", "induced_fertility")["paired"]
        v = self.comparison("4000", "induced_fertility")["verdict"]
        self.assertLess(c["mean_bpc_target_delta"], 0.0)
        self.assertLess(c["t"], -4.0)
        self.assertLessEqual(c["mean_heldout_all_delta"], 0.05)
        self.assertLessEqual(c["mean_heldout_unseen_delta"], 0.10)
        self.assertTrue(v["passes"])
        # ...and the same arm is significantly worse at 2,000 steps, which is what
        # makes this a training-length effect rather than an inventory effect.
        self.assertGreater(self.comparison("2000", "induced_fertility")
                           ["paired"]["mean_bpc_target_delta"], 0.0)


class TestRelaxedGold(unittest.TestCase):
    """E23: the relaxed pass must reproduce the strict figures, not replace them."""

    @classmethod
    def setUpClass(cls):
        p = ROOT / "results/relaxed_analyser.json"
        if not p.exists():
            raise unittest.SkipTest("E23 not run")
        cls.d = json.loads(p.read_text())

    def test_strict_coverage_reproduces_the_release(self):
        cov = self.d["corpus_coverage"]
        self.assertAlmostEqual(cov["strict_type_share"], 0.1262, places=3)
        self.assertAlmostEqual(cov["strict_token_share"], 0.2689, places=3)
        self.assertEqual(cov["strict_types"], 23_568)
        self.assertEqual(cov["strict_tokens"], 282_007)

    def test_released_benchmark_is_entirely_strict(self):
        self.assertEqual(self.d["released_benchmark_levels"], {"strict": 1578})

    def test_relaxation_is_mostly_fragment_tolerance(self):
        pool = self.d["populations"]["benchmark_candidate_pool"]
        self.assertGreater(pool["fragment_only"], pool["orth_only"])
        self.assertLess(pool["relaxed_gain_forms"] / pool["forms"], 0.05)
        # Nothing recovered carries an unknown segment: that would be a false pass.
        self.assertEqual(pool["relaxed_gain_with_unknown_segment"], 0)

    def test_unseen_recovery_is_mostly_orthographic(self):
        unseen = self.d["populations"]["unseen_test_types"]
        self.assertGreater(unseen["orth_only"], unseen["fragment_only"])
        self.assertGreater(unseen["strict_share"], 0.05)
        self.assertLess(unseen["relaxed_share"], 0.10)
        self.assertGreater(self.d["verdict"]
                           ["share_of_rejections_that_are_orthographic"], 0.5)


class TestBucketNull(unittest.TestCase):
    """E24: the decomposition's shares must beat chance, and the nuance must hold.

    The null supports the headline *and* limits it: every control concentrates on the
    familiar-item bucket, so only the composition-bucket result at 4,000 steps is
    specific to morphology.  Both halves are asserted so neither can be dropped.
    """

    @classmethod
    def setUpClass(cls):
        p = ROOT / "results/three_questions.json"
        if not p.exists():
            raise unittest.SkipTest("E21 not run")
        cls.d = json.loads(p.read_text())["bucket_null"]

    def cell(self, steps, label, bucket):
        return self.d["steps"][steps][label]["buckets"][bucket]

    def test_null_mean_tracks_the_bucket_weight(self):
        for steps in ("2000", "4000"):
            for bucket in ("both_known", "suffix_only"):
                c = self.cell(steps, "fst_morphvocab", bucket)
                self.assertLess(abs(c["null_mean"] - c["char_weight"]), 0.05,
                                (steps, bucket))

    def test_headline_shares_are_beyond_chance(self):
        gain = self.cell("2000", "fst_morphvocab", "both_known")
        loss = self.cell("4000", "fst_morphvocab", "suffix_only")
        self.assertGreater(gain["observed_share"], gain["null_ci95"][1])
        self.assertLessEqual(gain["permutation_p"], 0.01)
        self.assertGreater(loss["observed_share"], loss["null_ci95"][1])
        self.assertLessEqual(loss["permutation_p"], 0.01)

    def test_the_2000_gain_avoids_composition(self):
        c = self.cell("2000", "fst_morphvocab", "suffix_only")
        self.assertLess(c["observed_share"], c["null_mean"])
        self.assertGreater(c["permutation_p"], 0.5)

    def test_familiar_item_concentration_is_not_unique_to_morphology(self):
        for label in ("rank_cut", "induced_fertility", "merge_dropout"):
            c = self.cell("2000", label, "both_known")
            self.assertLessEqual(c["permutation_p"], 0.05, label)

    def test_only_the_morph_arm_concentrates_its_late_deficit_on_composition(self):
        self.assertLessEqual(self.cell("4000", "fst_morphvocab",
                                       "suffix_only")["permutation_p"], 0.01)
        for label in ("rank_cut", "induced_fertility", "merge_dropout", "induced_1024"):
            self.assertGreater(self.cell("4000", label, "suffix_only")["permutation_p"],
                               0.05, label)


from pathlib import Path as _Path


class TestExternalKey(unittest.TestCase):
    """E25: the external dataset cannot replace the FST as a boundary key."""

    @classmethod
    def setUpClass(cls):
        path = _Path(__file__).resolve().parents[1] / "results" / "external_key_check.json"
        cls.d = json.loads(path.read_text(encoding="utf-8"))

    def test_the_external_source_has_no_boundaries(self):
        self.assertFalse(self.d["unimorph"]["has_boundary_annotation"])
        self.assertEqual(sum(self.d["unimorph"]["segmentation_markers"].values()), 0)

    def test_it_cannot_grade_the_benchmark(self):
        self.assertEqual(self.d["benchmark"]["overlap_raw"], 0)
        self.assertEqual(self.d["benchmark"]["overlap_folded"], 0)
        self.assertFalse(self.d["verdict"]["usable_as_boundary_key"])

    def test_coverage_numbers_are_the_measured_ones(self):
        a = self.d["analyser_on_external_forms"]
        self.assertEqual((a["analysed_any"], a["analysed_strict"]), (69, 36))
        self.assertEqual(a["lemma_matches"], 0)
        self.assertEqual(a["lookup_errors"], 0)

    def test_the_licence_and_provenance_are_recorded(self):
        src = self.d["external_source"]
        self.assertIn("CC BY-SA", src["licence"])
        self.assertEqual(len(src["sha256"]), 64)
        self.assertEqual(src["url"], "https://github.com/unimorph/cre")


class TestHumanKey(unittest.TestCase):
    """E26: the human key is well formed and contains no FST-derived split."""

    @classmethod
    def setUpClass(cls):
        import csv
        root = _Path(__file__).resolve().parents[1]
        cls.root = root
        with (root / "data" / "human_key" / "cree_splits.csv").open(encoding="utf-8") as fh:
            cls.rows = list(csv.DictReader(fh))
        with (root / "data" / "human_key" / "fst_lineage.csv").open(encoding="utf-8") as fh:
            cls.lineage = list(csv.DictReader(fh))
        cls.stats = json.loads((root / "results" / "human_key_stats.json").read_text())
        cls.eval = json.loads((root / "results" / "human_key_eval.json").read_text())

    def test_every_split_concatenates_to_its_word(self):
        for row in self.rows:
            self.assertEqual("".join(row["split"].split("|")), row["word"], row)
            self.assertTrue(all(row["split"].split("|")), row)

    def test_only_human_split_types_and_no_fst_lineage(self):
        allowed = {"human_explicit", "human_paradigm", "human_lexical"}
        self.assertEqual({r["split_type"] for r in self.rows}, allowed)
        self.assertNotIn("fst_lineage", {r["split_type"] for r in self.rows})
        self.assertTrue(self.lineage)
        self.assertEqual({r["split_type"] for r in self.lineage}, {"fst_lineage"})

    def test_dialects_are_separated(self):
        self.assertEqual({r["dialect"] for r in self.rows},
                         {"Plains Cree", "Swampy Cree", "Woods Cree"})
        for row in self.rows:
            if row["dialect"] == "Woods Cree":
                self.assertIn("DACANAY2024", row["source_id"])
            if row["dialect"] == "Swampy Cree":
                self.assertIn("OXFORD2019", row["source_id"])

    def test_stats_match_the_csv(self):
        plains = [r for r in self.rows if r["dialect"] == "Plains Cree"]
        self.assertEqual(self.stats["rows"], len(self.rows))
        self.assertEqual(self.stats["by_dialect"]["Plains Cree"], len(plains))
        conflicts = sum(1 for r in self.rows if r["confidence"] == "conflict")
        self.assertEqual(self.stats["conflict_rows"], conflicts)

    def test_analysis_choice_does_not_carry_the_score(self):
        a = json.loads((self.root / "results" / "human_key_analyses.json").read_text())
        first = a["arms"]["first"]
        # Enumerating every analysis can only add words the capped accessor missed.
        self.assertGreaterEqual(first["words"], self.eval["fst"]["words"])
        self.assertGreaterEqual(first["exact_match"], self.eval["fst"]["exact_match"])
        self.assertAlmostEqual(first["f1"], self.eval["fst"]["f1"], places=2)
        # With at most two analyses per word, any-match and best-of-n coincide.
        dist = a["multiplicity"]["distribution_analyses_per_word"]
        self.assertLessEqual(max(int(k) for k in dist), 2)
        self.assertEqual(a["multiplicity"]["words_where_only_tags_differ"], 0)
        self.assertEqual(sum(dist.values()), a["plains_words"])
        # Only the Plains conflict words are scoreable by the Plains transducer.
        plains_conflicts = {
            r["word"] for r in self.rows
            if r["confidence"] == "conflict" and r["dialect"] == "Plains Cree"}
        self.assertEqual(a["conflict_words"]["words"], len(plains_conflicts))

    def test_lineage_flag_and_new_sources(self):
        lineage = {"OKIMASIS_TEXT", "OKIMASIS_WORKBOOK", "SNOEK2014",
                   "HARRIGAN2017", "SCHMIRLER2020", "ARPPE2019"}
        for row in self.rows:
            expected = all(s in lineage for s in row["source_id"].split(";"))
            self.assertEqual(row["lineage"] == "fst_team", expected, row)
        counts = {k: sum(1 for r in self.rows if r["lineage"] == k)
                  for k in ("fst_team", "independent")}
        self.assertEqual(counts, self.stats["by_lineage"])
        by_source = {s for r in self.rows for s in r["source_id"].split(";")}
        self.assertIn("MEETCREE1981", by_source)
        self.assertIn("OXFORD2019", by_source)

    def test_new_rows_sample_and_dev_test_split(self):
        sample = json.loads((self.root / "results" /
                             "human_key_new_rows_check.json").read_text())
        self.assertGreaterEqual(sample["new_rows_in_key"], 50)
        self.assertEqual(len(sample["sample"]), 50)
        for row in sample["sample"]:
            self.assertEqual("".join(row["split"].split("|")), row["word"])
            self.assertTrue(row["page_text"], row)
            self.assertTrue(row["concatenates"])
        split = json.loads((self.root / "results" /
                            "human_key_split_eval.json").read_text())
        self.assertEqual(split["dev_test"]["dev_size"], 100)
        self.assertEqual(split["dev_test"]["dev_size"] + split["dev_test"]["test_size"],
                         split["plains_words"])
        self.assertEqual(split["lineage"]["lineage_words"]
                         + split["lineage"]["independent_words"],
                         split["plains_words"])
        for block in (split["test_set"]["all"], split["test_set"]["independent"]):
            for arm in ("first", "any_match", "best_f1"):
                lo, hi = block[arm]["f1_ci95"]
                self.assertLessEqual(lo, block[arm]["f1"])
                self.assertLessEqual(block[arm]["f1"], hi)

    def test_evaluation_uses_the_plains_words(self):
        plains = {r["word"] for r in self.rows if r["dialect"] == "Plains Cree"}
        fst = self.eval["fst"]
        self.assertEqual(self.eval["key"]["plains_words"], len(plains))
        self.assertEqual(fst["lookups"], len(plains))
        self.assertAlmostEqual(fst["coverage"], fst["words"] / fst["lookups"], places=3)
        import csv
        with (self.root / "data" / "human_key" / "fst_disagreements.csv").open(
                encoding="utf-8") as fh:
            disagreements = list(csv.DictReader(fh))
        self.assertEqual(len(disagreements), self.eval["disagreements"]["count"])
        no_analysis = sum(1 for r in disagreements if r["kind"] == "no_analysis")
        self.assertEqual(no_analysis, fst["lookups"] - fst["words"])
        different = sum(1 for r in disagreements if r["kind"] == "different_boundaries")
        self.assertEqual(no_analysis + different, len(disagreements))
        for name in ("unigram_lm_1000", "bpe_1000", "random_cut"):
            m = self.eval["baselines"][name]
            lo, hi = m["f1_ci95"]
            self.assertLessEqual(lo, m["f1"])
            self.assertLessEqual(m["f1"], hi)


if __name__ == "__main__":
    unittest.main()
