"""One harness, one fold set, one table: the key evaluation for E31 and after.

    python cree_morphology/experiments/e31/e31_key_eval.py

Scores the GiellaLT FST and the nine frozen E31 arms on the identical folds
from `cree_morphology/experiments/e31/e31_lib.py:key_folds()`, with gold from `key_gold()`.  Nothing is
trained: the arms are read from their frozen payloads through `L.Tok(arm)`, and
the FST is a fixed transducer.  The key is scoring-only.

Three subsets, per `docs/EVAL_PROTOCOL.md`:
  * all key words (463)                          -- exploratory
  * independent of the FST team (48)             -- primary confirmatory
  * unseen in training text (351)                -- leakage control

Writes `results/e31_key_eval.json`.  Every later segmentation number must come
from that file.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402
from cree_morphology.evaluation.eval_human_key_analyses import (  # noqa: E402
    boundary_f1, load_rows, verified_analyses)
from cree_morphology.common.fst_index import FSTIndex, boundaries  # noqa: E402

KEY = ROOT / "data" / "human_key" / "cree_splits.csv"
OUT = ROOT / "results" / "e31_key_eval.json"
BOOT_REPS = 2_000
BOOT_SEED = 17
FST_RULES = ("first", "any_match", "best_f1")
ARMS = ("bpe", "unigram", "morfessor", "samds", "bpe_dropout",
        "unigram_sample", "morph_bpe", "samds_no_slot", "samds_no_mdl")
INDEPENDENT_SOURCES = {"MEETCREE1981", "OXFORD2019"}
GATE = 0.95


def load_key():
    primary, variants, groups = load_rows(KEY)
    return primary, variants, groups


def independent_words(groups) -> set[str]:
    """Every row for the word cites only MEETCREE1981 or OXFORD2019."""
    out = set()
    for word, rows in groups.items():
        srcs = {s for row in rows for s in row["source_id"].split(";") if s}
        if srcs and srcs <= INDEPENDENT_SOURCES:
            out.add(word)
    return out


def training_words() -> set[str]:
    words: set[str] = set()
    for doc in L.read_lm(L.DATA / "lm_train.jsonl"):
        words.update(doc["words"])
    return words


def predicts(analyses, variants, first_split):
    """The three analysis-choice rules, each word -> parts or None."""
    first, any_match, best = {}, {}, {}
    for word, alist in analyses.items():
        if not alist:
            first[word] = any_match[word] = best[word] = None
            continue
        first[word] = alist[0]["morphs"]
        printed = {v for v in variants[word]}
        hit = [a for a in alist if "|".join(a["morphs"]) in printed]
        any_match[word] = hit[0]["morphs"] if hit else alist[0]["morphs"]
        gold = first_split[word].split("|")
        best[word] = max(alist, key=lambda a: (boundary_f1(a["morphs"], gold),
                                               a["morphs"] == gold))["morphs"]
    return {"first": first, "any_match": any_match, "best_f1": best}


def per_word(pred: dict, words: list[str], gold: dict[str, list[str]]) -> list:
    """(present, tp, fp, fn, missed-gold, exact) per word."""
    rows = []
    for w in words:
        g = set(boundaries(gold[w]))
        parts = pred.get(w)
        if parts is None:
            rows.append((0, 0, 0, 0, len(g), 0))
            continue
        f = set(boundaries(parts))
        rows.append((1, len(g & f), len(f - g), len(g - f), 0,
                     int(parts == gold[w])))
    return rows


def f1_from(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def row(rows, n_words: int, rng) -> dict:
    arr = np.array(rows, dtype=np.int64)
    present, tp, fp, fn, miss, exact = (arr[:, i] for i in range(6))
    TP, FP, FN = int(tp.sum()), int(fp.sum()), int(fn.sum())
    scored = int(present.sum())
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    out = {
        "words": n_words,
        "analysed": scored,
        "coverage": round(scored / n_words, 4),
        "tp": TP, "fp": FP, "fn": FN,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(f1_from(TP, FP, FN), 4),
        "exact_match": round(float(exact.sum()) / scored, 4) if scored else None,
        "f1_penalising_no_analysis": round(
            f1_from(TP, FP, FN + int(miss.sum())), 4),
    }
    idx = rng.integers(0, len(rows), size=(BOOT_REPS, len(rows)))
    t, f, n, m = tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1), miss[idx].sum(1)
    f1s = np.where((t + f + n) > 0,
                   2 * t / np.maximum(2 * t + f + n, 1), 0.0)
    pen = np.where((t + f + n + m) > 0,
                   2 * t / np.maximum(2 * t + f + n + m, 1), 0.0)
    out["f1_ci95"] = [round(float(np.percentile(f1s, 2.5)), 4),
                      round(float(np.percentile(f1s, 97.5)), 4)]
    out["f1_penalised_ci95"] = [round(float(np.percentile(pen, 2.5)), 4),
                                round(float(np.percentile(pen, 97.5)), 4)]
    return out


def evaluate(pred, words, gold, folds, rng) -> dict:
    rows = per_word(pred, words, gold)
    pooled = row(rows, len(words), rng)
    fold_rows = []
    where = {w: i for i, f in enumerate(folds) for w in f}
    for i in range(len(folds)):
        fw = [w for w in words if where[w] == i]
        fold_rows.append({"fold": i + 1,
                          **row(per_word(pred, fw, gold), len(fw), rng)})
    pooled["macro_f1"] = round(
        sum(r["f1"] for r in fold_rows) / len(fold_rows), 4)
    return {"folds": fold_rows, "pooled": pooled,
            "macro_f1": pooled["macro_f1"]}


def main() -> int:
    primary, variants, groups = load_key()
    words = sorted(primary)
    folds = L.key_folds()
    gold_off = L.key_gold()
    # Gold is the first row in file order, which is what key_gold() encodes.
    # load_rows() orders conflict words by split_type, so it is used only for
    # the printed variants and the source groups, never for gold.
    first_row: dict[str, dict] = {}
    for r in L.key_rows():
        first_row.setdefault(r["word"], r)
    gold_parts = {w: first_row[w]["split"].split("|") for w in words}
    gold_sets = {w: set(boundaries(gold_parts[w])) for w in words}

    # The folds and the harness must agree on gold before anything is scored.
    assert set(gold_parts) == set(gold_off) == set(words)
    for w in words:
        assert gold_off[w] == gold_sets[w], w
    flat = [w for f in folds for w in f]
    assert len(flat) == len(set(flat)) == len(words), "folds do not partition"

    train = training_words()
    seen = [w for w in words if w in train]
    unseen = [w for w in words if w not in train]
    independent = sorted(independent_words(groups))
    indep_set = set(independent)

    print(f"key words {len(words)}; folds {[len(f) for f in folds]}; "
          f"independent {len(independent)}; unseen {len(unseen)} "
          f"(excluded {len(seen)})")

    idx = FSTIndex()
    analyses = {w: verified_analyses(idx, w) for w in words}
    first_split = {w: "|".join(gold_parts[w]) for w in words}
    rules = predicts(analyses, variants, first_split)
    arms = {a: L.Tok(a) for a in ARMS}
    arm_pred = {a: {w: tok.pieces(w) for w in words}
                for a, tok in arms.items()}

    subsets = {
        "all": words,
        "independent": independent,
        "unseen": unseen,
    }

    rng = np.random.default_rng(BOOT_SEED)
    fst_out = {}
    for rule in FST_RULES:
        per_fold = evaluate(rules[rule], words, gold_parts, folds, rng)
        fst_out[rule] = {
            "rule": rule,
            "definition": {
                "first": "first verified analysis in lookup order",
                "any_match": ("first analysis whose split matches any printed "
                              "split for the word, else the first"),
                "best_f1": ("oracle: highest boundary F1 against the printed "
                            "split; sensitivity only, never a headline"),
            }[rule],
            "folds": per_fold["folds"],
            "pooled": per_fold["pooled"],
            "macro_f1": per_fold["macro_f1"],
        }
    for rule in ("any_match", "best_f1"):
        # Keep the file from bloating: per-fold rows only for the headline.
        fst_out[rule].pop("folds", None)

    fst_by_subset = {
        name: {"words": len(ws),
               **row(per_word(rules["first"], ws, gold_parts), len(ws), rng)}
        for name, ws in subsets.items()
    }

    arms_out = {}
    for arm in ARMS:
        pred = arm_pred[arm]
        per_fold = evaluate(pred, words, gold_parts, folds, rng)
        by_subset = {"all": per_fold["pooled"]}
        for name in ("independent", "unseen"):
            ws = subsets[name]
            by_subset[name] = row(per_word(pred, ws, gold_parts), len(ws), rng)
        arms_out[arm] = {
            "folds": per_fold["folds"],
            "pooled": per_fold["pooled"],
            "macro_f1": per_fold["macro_f1"],
            "by_subset": by_subset,
        }

    gate_vals = {name: fst_by_subset[name]["f1_penalising_no_analysis"]
                 for name in subsets}
    gate_passes = all(v >= GATE for v in gate_vals.values())
    failing = [f"{k} {v:.4f}" for k, v in gate_vals.items() if v < GATE]
    gate = {
        "threshold": GATE,
        "rule": ("pooled first-analysis F1 with unanalysed words counted as "
                 "misses, on all three subsets"),
        "fst_gate": gate_vals,
        "gate_passes": gate_passes,
        "escalation_licensed": gate_passes,
        "reason": ("all three subsets clear 0.95" if gate_passes else
                   "below 0.95 on: " + "; ".join(failing)
                   + ". The 1,578-form benchmark stays descriptive and no "
                     "larger secondary test set is licensed."),
    }

    # What the older, incompatible protocols reported (read-only comparison).
    consistency = {}
    try:
        old = json.loads((ROOT / "results" / "human_key_eval.json").read_text())
        f = old["fst"]
        consistency["human_key_eval"] = {
            "words": f["words"], "f1": f["f1"], "coverage": f["coverage"],
            "f1_penalising_no_analysis": f["f1_penalising_no_analysis"],
            "rule": "first verified analysis, lookup capped at six analyses",
        }
    except Exception as exc:                       # noqa: BLE001
        consistency["human_key_eval"] = {"status": f"NOT_AVAILABLE ({exc})"}
    try:
        old = json.loads((ROOT / "results" / "human_key_analyses.json").read_text())
        a = old["arms"]["first"]
        consistency["human_key_analyses"] = {
            "words": a["words"], "f1": a["f1"], "coverage": a["coverage"],
            "f1_penalising_no_analysis": a["f1_penalising_no_analysis"],
            "rule": "first verified analysis, uncapped enumeration",
        }
    except Exception as exc:                       # noqa: BLE001
        consistency["human_key_analyses"] = {"status": f"NOT_AVAILABLE ({exc})"}
    try:
        old = json.loads((ROOT / "results" / "human_key_split_eval.json").read_text())
        a = old["whole_key_arms"]["independent"]["first"]
        consistency["human_key_split_eval_independent"] = {
            "words": a["words"], "f1": a["f1"], "coverage": a["coverage"],
            "f1_penalising_no_analysis": a["f1_penalising_no_analysis"],
            "rule": ("100-word dev split removed; independent = not every "
                     "source in the lineage list (52 words, 46 analysed)"),
        }
    except Exception as exc:                       # noqa: BLE001
        consistency["human_key_split_eval_independent"] = {
            "status": f"NOT_AVAILABLE ({exc})"}

    payload = {
        "experiment": ("E31+ key evaluation: FST and nine frozen arms on one "
                       "fold set"),
        "generated_by": "cree_morphology/experiments/e31/e31_key_eval.py",
        "key_file": "data/human_key/cree_splits.csv",
        "key_sha256": hashlib.sha256(KEY.read_bytes()).hexdigest(),
        "plains_words": len(words),
        "plains_rows": sum(len(r) for r in groups.values()),
        "folds": {
            "n": len(folds), "seed": L.FOLD_SEED,
            "sizes": [len(f) for f in folds],
            "assignment": {w: i + 1 for i, f in enumerate(folds) for w in f},
            "rule": "greedy balance by key stem, from cree_morphology/experiments/e31/e31_lib.py:key_folds",
        },
        "subsets": {
            "all": {"words": len(words), "status": "exploratory"},
            "independent": {
                "words": len(independent),
                "status": "primary confirmatory",
                "rule": ("every row's source_id is MEETCREE1981 or OXFORD2019"),
                "word_list": independent,
                "analysed_by_fst": fst_by_subset["independent"]["analysed"],
            },
            "unseen": {
                "words": len(unseen),
                "status": "leakage control",
                "rule": ("key words absent, after cree_morphology/experiments/e31/e31_lib.py:words_of "
                         "normalisation, from data/lm_train.jsonl"),
                "excluded_words": seen,
                "excluded_count": len(seen),
                "excluded_pct": round(100 * len(seen) / len(words), 1),
            },
        },
        "bootstrap": {"unit": "word", "reps": BOOT_REPS, "seed": BOOT_SEED},
        "analysis_choice": {
            "headline": "first",
            "analyses_per_word": {
                str(k): sum(1 for a in analyses.values() if len(a) == k)
                for k in sorted({len(a) for a in analyses.values()})},
            "words_analysed": sum(1 for a in analyses.values() if a),
        },
        "fst": fst_out,
        "fst_by_subset": fst_by_subset,
        "arms": arms_out,
        "gate": gate,
        "consistency": consistency,
        "notes": [
            "Every score is on the key's 463 Plains Cree words; the FST is "
            "never the target of a primary claim.",
            "Coverage is analysed words / subset words; the penalised F1 "
            "counts an unanalysed word's human boundaries as misses.",
            "The independent subset is 48 words by the source column; 46 of "
            "them receive an FST analysis, which is the 46 in "
            "results/human_key_split_eval.json. The lineage column marks 51 "
            "words independent and is not used: three carry a lineage source.",
            "The unseen-in-training count is 112 excluded (24.2 %), recomputed "
            "from data/lm_train.jsonl; the earlier claim of 89 (19.2 %) is "
            "wrong and is recorded in the report.",
            "The six-analysis cap explains the older 297-word / 0.8804 FST "
            "number; uncapped first-analysis enumeration yields 315 words / "
            "0.8794 in results/human_key_analyses.json.",
        ],
    }
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print("\nFST, first analysis")
    for name in ("all", "independent", "unseen"):
        s = fst_by_subset[name]
        print(f"  {name:12s} words {s['words']:3d} analysed {s['analysed']:3d} "
              f"cov {s['coverage']:.3f} F1 {s['f1']:.4f} "
              f"penalised {s['f1_penalising_no_analysis']:.4f}")
    print(f"gate passes: {gate_passes} ({gate['reason']})")
    print("\nArms, all key words (pooled F1)")
    for arm in ARMS:
        print(f"  {arm:20s} {arms_out[arm]['pooled']['f1']:.4f}  "
              f"independent {arms_out[arm]['by_subset']['independent']['f1']:.4f}"
              f"  unseen {arms_out[arm]['by_subset']['unseen']['f1']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
