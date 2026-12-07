"""Evaluation-repair invariants: folds, subsets, gate, benchmark composition.

These tests read `results/e31_key_eval.json` and the key/benchmark files.  They
touch no GPU and train nothing.
"""
from __future__ import annotations

import csv
import json
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402
import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402

KEYJSON = ROOT / "results" / "e31_key_eval.json"
CSV = ROOT / "data" / "human_key" / "cree_splits.csv"
BENCH = ROOT / "results" / "unseen_form_benchmark.jsonl"
INDEPENDENT = {"MEETCREE1981", "OXFORD2019"}


def load():
    return json.loads(KEYJSON.read_text())


def plains_rows():
    with CSV.open(encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["dialect"] == "Plains Cree"]


class TestFolds(unittest.TestCase):
    def test_cover_every_word_exactly_once(self):
        words = sorted({r["word"] for r in plains_rows()})
        flat = [w for f in L.key_folds() for w in f]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(sorted(flat), words)

    def test_no_stem_straddles_folds(self):
        stem = {}
        for p in S.pair_rows(L.key_rows()):
            stem.setdefault(p["word"], p["stem"])
        seen = {}
        for i, fold in enumerate(L.key_folds()):
            for w in fold:
                if stem[w] in seen:
                    self.assertEqual(seen[stem[w]], i,
                                     f"stem {stem[w]} in folds "
                                     f"{seen[stem[w]]} and {i}")
                else:
                    seen[stem[w]] = i

    def test_json_assignment_matches(self):
        d = load()
        where = {w: i + 1 for i, f in enumerate(L.key_folds()) for w in f}
        self.assertEqual(d["folds"]["assignment"], where)


class TestSubsets(unittest.TestCase):
    def test_independent_words_are_non_lineage(self):
        groups = defaultdict(list)
        for r in plains_rows():
            groups[r["word"]].append(r)
        independent = {w for w, rows in groups.items()
                       if all({s for s in r["source_id"].split(";") if s}
                              <= INDEPENDENT for r in rows)}
        d = load()
        self.assertEqual(sorted(independent), sorted(d["subsets"]["independent"]["word_list"]))
        self.assertEqual(len(independent), 48)
        for w in d["subsets"]["independent"]["word_list"]:
            for r in groups[w]:
                for s in r["source_id"].split(";"):
                    self.assertIn(s, INDEPENDENT, f"{w} cites lineage source {s}")

    def test_unseen_excludes_exactly_the_training_words(self):
        train = set()
        for doc in L.read_lm(L.DATA / "lm_train.jsonl"):
            train.update(doc["words"])
        words = sorted({r["word"] for r in plains_rows()})
        seen = sorted(w for w in words if w in train)
        d = load()
        self.assertEqual(sorted(d["subsets"]["unseen"]["excluded_words"]), seen)
        self.assertEqual(d["subsets"]["unseen"]["excluded_count"], len(seen))
        self.assertEqual(len(seen), 112)
        self.assertEqual(d["subsets"]["unseen"]["words"], 463 - len(seen))

    def test_identical_word_sets_inside_each_subset(self):
        d = load()
        for name, sub in d["subsets"].items():
            for arm, a in d["arms"].items():
                self.assertEqual(a["by_subset"][name]["words"], sub["words"], arm)
            self.assertEqual(d["fst_by_subset"][name]["words"], sub["words"])
        for arm, a in d["arms"].items():
            self.assertEqual(a["pooled"]["words"], 463, arm)
        self.assertEqual(d["fst"]["first"]["pooled"]["words"], 463)

    def test_penalised_f1_never_exceeds_analysed_f1(self):
        d = load()
        rows = []
        for arm, a in d["arms"].items():
            rows += [(arm + "/fold", r) for r in a["folds"]]
            rows.append((arm + "/pooled", a["pooled"]))
            rows += [(arm + "/" + k, v) for k, v in a["by_subset"].items()]
        rows += [("fst/fold", r) for r in d["fst"]["first"]["folds"]]
        rows.append(("fst/pooled", d["fst"]["first"]["pooled"]))
        rows += [("fst/" + k, v) for k, v in d["fst_by_subset"].items()]
        for name, r in rows:
            self.assertLessEqual(r["f1_penalising_no_analysis"], r["f1"] + 1e-9, name)


class TestGate(unittest.TestCase):
    def test_gate_fails_on_current_numbers(self):
        g = load()["gate"]
        self.assertFalse(g["gate_passes"])
        self.assertFalse(g["escalation_licensed"])
        self.assertEqual(g["threshold"], 0.95)
        for name, value in g["fst_gate"].items():
            self.assertLess(value, 0.95, name)
            self.assertIn("below 0.95", g["reason"])

    def test_headline_rule_is_first(self):
        d = load()
        self.assertEqual(d["analysis_choice"]["headline"], "first")
        self.assertEqual(d["fst"]["first"]["pooled"]["words"], 463)


class TestBenchmarkComposition(unittest.TestCase):
    """The benchmark file is authoritative; the prose list is the one that differs.

    `docs/BENCHMARK_AND_EVALUATION.md` prints 372/361/315/271/163/90/6, but
    counting `n_morph_boundaries` in results/unseen_form_benchmark.jsonl gives
    395/362/294/268/163/90/6.  The file wins; the prose is a known disagreement
    reported in the final summary and must not be copied onto a page.
    """

    def composition(self):
        c = Counter()
        n = 0
        for line in BENCH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c[json.loads(line)["n_morph_boundaries"]] += 1
                n += 1
        return c, n

    def test_sums_to_1578_and_matches_the_file(self):
        c, n = self.composition()
        self.assertEqual(n, 1578)
        self.assertEqual(sum(c.values()), 1578)
        self.assertEqual([c[k] for k in range(7)],
                         [395, 362, 294, 268, 163, 90, 6])

    def test_documented_list_is_the_known_mismatch(self):
        documented = [372, 361, 315, 271, 163, 90, 6]
        c, _ = self.composition()
        self.assertEqual(sum(documented), 1578)
        self.assertNotEqual(documented, [c[k] for k in range(7)])


if __name__ == "__main__":
    unittest.main()
