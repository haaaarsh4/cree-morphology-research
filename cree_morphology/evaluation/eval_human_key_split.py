"""E27: the enlarged human key: dev/test split, lineage split, analysis choice.

The key was extended with two independent sources (Wolfart & Carroll 1981 and
the printed examples in Oxford's Algonquian chapter).  This script reports the
numbers the extension changes:

  * 100 Plains Cree words are held out as development data (seeded sample);
    every headline number is the rest, the test set;
  * every arm is scored under the three analysis-choice rules (first analysis,
    any analysis that matches a printed split, best-F1 over analyses), with
    percentile bootstrap intervals over test words;
  * the same arms are repeated on the rows that owe nothing to the GiellaLT
    transducer (`lineage == fst_team` marks Okimāsis, Snoek, Harrigan,
    Schmirler and Arppe), because those rows are not independent evidence;
  * the dictionary-free baselines (unigram-LM, BPE, random cut) are retrained
    on the plain training text and rescored on the same test words.

    python cree_morphology/evaluation/eval_human_key_split.py

Outputs `results/human_key_split_eval.json`.
"""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cree_morphology.common.fst_index import FSTIndex  # noqa: E402
from cree_morphology.evaluation.eval_human_key import (  # noqa: E402
    bootstrap_ci, bpe_arm, random_arm, score, spans, train_types, unigram_arm)
from cree_morphology.evaluation.eval_human_key_analyses import (  # noqa: E402
    boundary_f1, load_rows, penalise, verified_analyses)
from cree_morphology.tokenization.unsupervised_structure import _viterbi  # noqa: E402

OUT = ROOT / "results" / "human_key_split_eval.json"
DEV_SIZE = 100
SEED = 23
LINEAGE = {"OKIMASIS_TEXT", "OKIMASIS_WORKBOOK", "SNOEK2014", "HARRIGAN2017",
           "SCHMIRLER2020", "ARPPE2019"}


def word_is_lineage(word: str, groups: dict[str, list[dict]]) -> bool:
    """A word counts as FST-team lineage only if every row for it is lineage."""
    return all(s in LINEAGE for row in groups[word]
               for s in row["source_id"].split(";"))


def arms_for(words: list[str], primary: dict[str, dict], variants: dict[str, list[str]],
             analyses: dict[str, list[dict]]) -> tuple[dict, dict]:
    sub = {w: primary[w] for w in words}
    first, any_match, best = {}, {}, {}
    for w in words:
        alist = analyses[w]
        if not alist:
            first[w] = any_match[w] = best[w] = None
            continue
        first[w] = alist[0]["morphs"]
        hit = [a for a in alist if "|".join(a["morphs"]) in variants[w]]
        any_match[w] = hit[0]["morphs"] if hit else alist[0]["morphs"]
        gold = spans(primary[w]["split"])
        best[w] = max(alist, key=lambda a: (boundary_f1(a["morphs"], gold),
                                            a["morphs"] == gold))["morphs"]
    out = {}
    for name, pred in (("first", first), ("any_match", any_match),
                       ("best_f1", best)):
        s = penalise(score(pred, sub), pred, sub)
        s.update(bootstrap_ci(pred, sub))
        out[name] = s
    return out, first


def baseline_scores(pred: dict[str, list[str] | None], words: list[str],
                    primary: dict[str, dict]) -> dict:
    sub = {w: primary[w] for w in words}
    p = {w: pred[w] for w in words}
    s = penalise(score(p, sub), p, sub)
    s.update(bootstrap_ci(p, sub))
    return s


def main() -> int:
    primary, variants, groups = load_rows()
    idx = FSTIndex()
    analyses = {w: verified_analyses(idx, w) for w in primary}

    words = sorted(primary)
    dev = sorted(random.Random(SEED).sample(words, DEV_SIZE))
    dev_set = set(dev)
    test = [w for w in words if w not in dev_set]
    lineage = {w for w in words if word_is_lineage(w, groups)}
    independent = set(words) - lineage
    print(f"Plains words: {len(words)}; dev {len(dev)}; test {len(test)}; "
          f"lineage {len(lineage)}; independent {len(independent)}")

    arms_test, _ = arms_for(test, primary, variants, analyses)
    arms_dev, _ = arms_for(dev, primary, variants, analyses)
    arms_lineage, _ = arms_for(sorted(lineage), primary, variants, analyses)
    arms_indep, _ = arms_for(sorted(independent), primary, variants, analyses)
    test_indep = [w for w in test if w in independent]
    test_lineage = [w for w in test if w in lineage]
    arms_test_indep, _ = arms_for(test_indep, primary, variants, analyses)
    arms_test_lineage, _ = arms_for(test_lineage, primary, variants, analyses)

    # Dictionary-free baselines, trained on the plain training text
    types = train_types()
    print(f"training types for the baselines: {len(types):,}")
    uni, logp = unigram_arm(primary, types)
    bpe = bpe_arm(primary, types)
    sample = list(types)[:5000]
    cuts = sum(len(_viterbi(w, logp, 0.0, 10)) - 1 for w in sample)
    slots = sum(len(w) - 1 for w in sample)
    rnd = random_arm(primary, cuts / slots if slots else 0.25)
    baselines = {
        name: baseline_scores(arm["pred"], test, primary)
        for name, arm in (("unigram_lm_1000", uni), ("bpe_1000", bpe),
                          ("random_cut", rnd))
    }
    baselines_test_indep = {
        name: baseline_scores(arm["pred"], test_indep, primary)
        for name, arm in (("unigram_lm_1000", uni), ("bpe_1000", bpe),
                          ("random_cut", rnd))
    }
    baselines_test_lineage = {
        name: baseline_scores(arm["pred"], test_lineage, primary)
        for name, arm in (("unigram_lm_1000", uni), ("bpe_1000", bpe),
                          ("random_cut", rnd))
    }

    # Multiplicity, for the record
    dist_analysis = collections.Counter(
        len({a["analysis"] for a in al}) for al in analyses.values())
    dist_split = collections.Counter(
        len({a["segmented"] for a in al}) for al in analyses.values())

    payload = {
        "experiment": "E27 — enlarged human key: dev/test, lineage split, "
                      "analysis choice",
        "generated_by": "cree_morphology/evaluation/eval_human_key_split.py",
        "key_file": "data/human_key/cree_splits.csv",
        "plains_words": len(primary),
        "dev_test": {
            "dev_size": len(dev), "test_size": len(test), "seed": SEED,
            "rule": ("sorted Plains words, random.Random(23).sample(100) for "
                     "development; every other word is test"),
            "dev_words": dev,
        },
        "lineage": {
            "definition": ("rows whose source is OKIMASIS_TEXT, "
                           "OKIMASIS_WORKBOOK, SNOEK2014, HARRIGAN2017, "
                           "SCHMIRLER2020 or ARPPE2019"),
            "lineage_words": len(lineage),
            "independent_words": len(independent),
            "test_lineage_words": len(test_lineage),
            "test_independent_words": len(test_indep),
        },
        "test_set": {"all": arms_test, "independent": arms_test_indep,
                     "lineage": arms_test_lineage},
        "dev_set": arms_dev,
        "whole_key_arms": {"independent": arms_indep, "lineage": arms_lineage},
        "baselines": {"test_all": baselines,
                      "test_independent": baselines_test_indep,
                      "test_lineage": baselines_test_lineage},
        "multiplicity": {
            "words": len(primary),
            "analysed": sum(1 for a in analyses.values() if a),
            "distribution_analyses_per_word": dict(sorted(dist_analysis.items())),
            "distribution_splits_per_word": dict(sorted(dist_split.items())),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")

    def line(name: str, s: dict) -> str:
        ci = s.get("f1_ci95", ["", ""])
        return (f"{name:22s} {s['precision']:6.3f} {s['recall']:6.3f} "
                f"{s['f1']:6.3f} [{ci[0]:.3f},{ci[1]:.3f}] "
                f"{s['exact_match']:6.3f} {s['words']:5d} "
                f"cov {s['coverage']:.3f}")

    for label, block, base in (
            ("TEST (all)", arms_test, baselines),
            ("TEST (independent)", arms_test_indep, baselines_test_indep),
            ("TEST (lineage)", arms_test_lineage, baselines_test_lineage),
            ("DEV", arms_dev, None)):
        print(f"\n== {label} ==")
        for arm in ("first", "any_match", "best_f1"):
            print(line(arm, block[arm]))
        if base:
            for name, s in base.items():
                print(line(name, s))
    print("\nwrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
