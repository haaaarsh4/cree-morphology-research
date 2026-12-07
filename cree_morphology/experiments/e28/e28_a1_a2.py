"""E28 Part A1/A2: why 148 Plains key words have no strict analysis, and what
the six-analysis cap costs.

Report only: this script writes JSON; it changes no data, gold or benchmark.

A1
  * classify every one of the 463 Plains key words as
      accepted (strict, within the six-analysis cap),
      beyond_cap (strict analysis exists, but only after rank 6),
      only_err (every analysis is an +Err/ fallback),
      clean_no_roundtrip (a clean analysis exists but the border generator
      cannot reproduce the surface),
      no_output (the analyser returns nothing at all);
  * report POS (from the verified training types) and key morpheme count for
    each class, with ten examples per class;
  * re-score the filter-rejected words and the whole test set under four
    increasingly permissive rules: strict/cap-6, strict/all, +Err/Orth, and
    every +Err/ pathway.

A2
  * remove the cap on the 23,568 released training types, the 1,578 benchmark
    items and the held-out text types; count newly analysed words and the
    effect on type/token coverage.

    python cree_morphology/experiments/e28/e28_a1_a2.py
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.common.fst_index import FSTIndex, TAG, boundaries, normalise, pos_of, words_of  # noqa: E402
from cree_morphology.evaluation.eval_human_key_analyses import load_rows  # noqa: E402

OUT = ROOT / "results" / "e28_a1_a2.json"
SEED = 23
DEV = 100


def read_jsonl(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def segmented(idx: FSTIndex, analysis: str, target: str):
    """Bordered surface from one analysis, if it reproduces `target`."""
    simple = TAG.sub("", analysis)
    for generated, _w in idx.generator.lookup(simple):
        marked = TAG.sub("", generated).replace("<", "|").replace(">", "|")
        parts = [p for p in marked.split("|") if p]
        marked = "|".join(parts)
        if marked and marked.replace("|", "") == target:
            return parts
    return None


def classify(idx: FSTIndex, word: str):
    target = normalise(word)
    raw = [a for a, _w in idx.analyser.lookup(target)]
    if not raw:
        return "no_output", raw, None
    clean = [a for a in raw if "Err/" not in a]
    verified = [a for a in clean if segmented(idx, a, target)]
    if verified:
        rank = min(i for i, a in enumerate(raw) if a in verified)
        return ("accepted" if rank < 6 else "beyond_cap"), raw, verified
    # No clean analysis reproduces the surface.
    return ("clean_no_roundtrip" if clean else "only_err"), raw, clean


def first_parts(idx: FSTIndex, word: str, mode: str):
    """First analysis that satisfies `mode` and reproduces the surface."""
    target = normalise(word)
    for analysis, _w in idx.analyser.lookup(target):
        if mode == "strict" and "Err/" in analysis:
            continue
        if mode == "orth" and "Err/" in analysis and "Err/Orth" not in analysis:
            continue
        parts = segmented(idx, analysis, target)
        if parts:
            return parts
    return None


def score(pred: dict, primary: dict) -> dict:
    tp = fp = fn = n = 0
    golds = {w: set(boundaries(primary[w]["split"].split("|"))) for w in primary}
    for w, parts in pred.items():
        if parts is None:
            continue
        n += 1
        found = set(boundaries(parts))
        tp += len(golds[w] & found)
        fp += len(found - golds[w])
        fn += len(golds[w] - found)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    missing = sum(len(golds[w]) for w, parts in pred.items() if parts is None)
    rp = tp / (tp + fn + missing) if tp + fn + missing else 0.0
    return {
        "words": len(pred), "analysed": n,
        "coverage": round(n / len(pred), 4) if pred else 0.0,
        "precision": round(p, 4), "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "recall_penalising_no_analysis": round(rp, 4),
        "f1_penalising_no_analysis":
            round(2 * p * rp / (p + rp), 4) if p + rp else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
    }


def main() -> int:
    primary, variants, groups = load_rows()
    words = sorted(primary)
    rng = random.Random(SEED)
    dev = set(rng.sample(words, DEV))
    test = [w for w in words if w not in dev]
    lineage_sources = {"OKIMASIS_TEXT", "OKIMASIS_WORKBOOK", "SNOEK2014",
                       "HARRIGAN2017", "SCHMIRLER2020", "ARPPE2019"}

    def is_lineage(w):
        return all(s in lineage_sources for row in groups[w]
                   for s in row["source_id"].split(";"))

    independent = [w for w in words if not is_lineage(w)]
    test_indep = [w for w in test if not is_lineage(w)]

    gold_pos = {r["word"]: r["pos"] for r in
                read_jsonl(ROOT / "data/gold/gold_train_types.jsonl.gz")}
    idx = FSTIndex()

    rows = {}
    for w in words:
        cls, raw, verified = classify(idx, w)
        rows[w] = {
            "class": cls,
            "n_raw": len(raw),
            "raw_head": raw[:3],
            "key_split": primary[w]["split"],
            "key_morphs": len(primary[w]["split"].split("|")),
            "pos": gold_pos.get(w, "not-in-training-types"),
            "source": primary[w]["source_id"],
        }

    classes = collections.Counter(r["class"] for r in rows.values())
    per_class = {}
    for cls in classes:
        ws = [w for w, r in rows.items() if r["class"] == cls]
        per_class[cls] = {
            "count": len(ws),
            "pos": dict(collections.Counter(rows[w]["pos"] for w in ws).most_common()),
            "fst_pos": dict(collections.Counter(
                pos_of(rows[w]["raw_head"][0]) if rows[w]["raw_head"] else "none"
                for w in ws).most_common()),
            "key_morphs": dict(sorted(collections.Counter(
                rows[w]["key_morphs"] for w in ws).items())),
            "examples": [
                {"word": w, "key_split": rows[w]["key_split"],
                 "n_raw": rows[w]["n_raw"], "raw_head": rows[w]["raw_head"]}
                for w in ws[:10]
            ],
        }

    arm_names = {
        "strict_cap6": "strict, first six analyses (the pipeline rule)",
        "strict_all": "strict, no cap",
        "orth_all": "strict + Err/Orth, no cap",
        "any_err_all": "every +Err/ pathway, no cap",
    }
    arms = {}
    for subset_name, subset in (("test", test), ("test_independent", test_indep),
                                ("rejected", [w for w in words
                                              if rows[w]["class"] in
                                              ("only_err", "clean_no_roundtrip")])):
        arms[subset_name] = {}
        for arm, desc in arm_names.items():
            if arm == "strict_cap6":
                pred = {w: (idx.analyse(w) or {}).get("morphs") for w in subset}
            else:
                mode = {"strict_all": "strict", "orth_all": "orth",
                        "any_err_all": "any"}[arm]
                pred = {w: first_parts(idx, w, mode) for w in subset}
            s = score(pred, {w: primary[w] for w in subset})
            s["rule"] = desc
            arms[subset_name][arm] = s

    # A2: the cap applied everywhere
    train = read_jsonl(ROOT / "data/gold/gold_train_types.jsonl.gz")
    bench = read_jsonl(ROOT / "data/gold/gold_heldout_benchmark.jsonl")
    train_types = {r["word"] for r in train}
    heldout_types = sorted({w for s in
                            (words_of(r["text"]) for r in
                             read_jsonl(ROOT / "data/lm_test.jsonl"))
                            for w in s if w not in train_types})

    def cap_effect(items, with_counts: bool):
        out = {"items": len(items), "analysed_cap6": 0, "analysed_all": 0,
               "newly_analysed": 0, "tokens": 0, "tokens_cap6": 0,
               "tokens_all": 0, "n_raw_gt6": 0, "examples": []}
        for r in items:
            w = r["word"]
            n = r.get("count", 1) if with_counts else 1
            out["tokens"] += n
            raw = idx.analyser.lookup(normalise(w))
            if len(raw) > 6:
                out["n_raw_gt6"] += 1
            cap = idx.analyse(w)
            if cap:
                out["analysed_cap6"] += 1
                out["tokens_cap6"] += n
            found = None
            if not cap:
                for analysis, _w in raw:
                    if "Err/" in analysis:
                        continue
                    parts = segmented(idx, analysis, normalise(w))
                    if parts:
                        found = parts
                        break
            if cap or found:
                out["analysed_all"] += 1
                out["tokens_all"] += n
            if found and not cap:
                out["newly_analysed"] += 1
                if len(out["examples"]) < 10:
                    out["examples"].append(
                        {"word": w, "n_raw": len(raw), "segmented": "|".join(found),
                         "count": r.get("count")})
        out["type_coverage_cap6"] = round(out["analysed_cap6"] / len(items), 4)
        out["type_coverage_all"] = round(out["analysed_all"] / len(items), 4)
        if with_counts:
            out["token_coverage_cap6"] = round(out["tokens_cap6"] / out["tokens"], 4)
            out["token_coverage_all"] = round(out["tokens_all"] / out["tokens"], 4)
        return out

    a2 = {
        "train_types": cap_effect(train, True),
        "benchmark": cap_effect(bench, False),
        "heldout_types": cap_effect([{"word": w} for w in heldout_types], False),
        "question_b_buckets": (
            "unaffected: the buckets are defined from raw counts (stem seen / "
            "not seen, ending frequency), never from the analyser; the cap "
            "changes no bucket assignment"),
    }

    payload = {
        "experiment": "E28 A1/A2 — unanalysed key words and the six-analysis cap",
        "key": "data/human_key/cree_splits_v1.csv",
        "plains_words": len(words),
        "dev_words": len(dev),
        "test_words": len(test),
        "independent_words": len(independent),
        "test_independent_words": len(test_indep),
        "a1": {"classes": dict(classes), "per_class": per_class, "arms": arms},
        "a2": a2,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({"classes": dict(classes), "arms": arms,
                      "a2": {k: ({kk: vv for kk, vv in v.items()
                                  if kk != "examples"} if isinstance(v, dict) else v)
                             for k, v in a2.items()}}, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
