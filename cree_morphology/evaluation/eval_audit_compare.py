"""Before/after evaluation for the human-key audit.

Runs the E27 protocol (100 development words, seed 23, rest test; first /
any-analysis / best-F1; independent subset) on

  v1        the key as audited,
  v2        the same rows with audit corrections, every row kept,
  v2 usable only the rows whose split is printed (drops not_cree,
            unsupported_split, unverified, reconstructed_from_table, duplicate).

    python cree_morphology/evaluation/eval_audit_compare.py

Writes results/human_key_audit_eval.json.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cree_morphology.common.fst_index import FSTIndex  # noqa: E402
from cree_morphology.evaluation.eval_human_key_split import arms_for, word_is_lineage  # noqa: E402
from cree_morphology.evaluation.eval_human_key_analyses import load_rows, verified_analyses  # noqa: E402

DATA = ROOT / "data" / "human_key"
V1 = DATA / "cree_splits_v1.csv"
V2 = DATA / "cree_splits_v2.csv"
USABLE = DATA / "audit" / "cree_splits_v2_usable.csv"
OUT = ROOT / "results" / "human_key_audit_eval.json"
DEV_SIZE, SEED = 100, 23
DROP = {"not_cree", "unsupported_split", "unverified",
        "reconstructed_from_table", "duplicate"}


def make_usable() -> None:
    rows = list(csv.DictReader(V2.open(encoding="utf-8", newline="")))
    keep = [r for r in rows if r["audit_status"] not in DROP]
    with USABLE.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(keep)
    print(f"usable rows {len(keep)} of {len(rows)}")


def block(primary, variants, analyses, words):
    return arms_for(words, primary, variants, analyses)[0]


def line(name, s):
    ci = s.get("f1_ci95", [0, 0])
    return (f"{name:20s} P {s['precision']:.3f} R {s['recall']:.3f} "
            f"F1 {s['f1']:.3f} [{ci[0]:.3f},{ci[1]:.3f}] "
            f"exact {s['exact_match']:.3f} n {s['words']} "
            f"cov {s['coverage']:.3f} pen {s['f1_penalising_no_analysis']:.3f}")


def main() -> int:
    make_usable()
    idx = FSTIndex()

    v1p, v1v, v1g = load_rows(V1)
    v2p, v2v, v2g = load_rows(V2)
    upp, upv, _ = load_rows(USABLE)

    words = sorted(v1p)
    dev = sorted(random.Random(SEED).sample(words, DEV_SIZE))
    dev_set = set(dev)
    test = [w for w in words if w not in dev_set]

    def run(primary, variants, groups):
        analyses = {w: verified_analyses(idx, w) for w in primary}
        lineage = {w for w in words if w in primary and word_is_lineage(w, groups)}
        indep = {w for w in words if w in primary} - lineage
        out = {
            "test_all": block(primary, variants, analyses, [w for w in test if w in primary]),
            "test_independent": block(primary, variants, analyses,
                                      [w for w in test if w in primary and w in indep]),
            "test_lineage": block(primary, variants, analyses,
                                  [w for w in test if w in primary and w in lineage]),
            "dev": block(primary, variants, analyses, [w for w in dev if w in primary]),
        }
        return out, {"words": len(primary), "lineage": len(lineage),
                     "independent": len(indep),
                     "test_words": sum(1 for w in test if w in primary),
                     "test_independent": sum(1 for w in test if w in primary and w in indep),
                     "test_lineage": sum(1 for w in test if w in primary and w in lineage),
                     "dev_words": sum(1 for w in dev if w in primary)}

    b1, c1 = run(v1p, v1v, v1g)
    b2, c2 = run(v2p, v2v, v2g)
    bu, cu = run(upp, upv, v2g)

    payload = {
        "experiment": "human-key audit before/after",
        "dev": {"size": DEV_SIZE, "seed": SEED},
        "keys": {"v1": {"file": str(V1.relative_to(ROOT)), **c1},
                 "v2": {"file": str(V2.relative_to(ROOT)), **c2},
                 "v2_usable": {"file": str(USABLE.relative_to(ROOT)), **cu}},
        "scores": {"v1": b1, "v2": b2, "v2_usable": bu},
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    for key, blk in (("v1", b1), ("v2", b2), ("v2_usable", bu)):
        print(f"\n== {key} ==")
        for section in ("test_all", "test_independent", "test_lineage", "dev"):
            print(f"-- {section}")
            for arm in ("first", "any_match", "best_f1"):
                print(line(arm, blk[section][arm]))
    print("\nwrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
