"""Re-score the FST against the human key under three analysis-choice rules.

`eval_human_key.py` reports one number.  That number depends on a choice the
transducer does not force: a word usually has several analyses, and the code
took the *first verified analysis in lookup order* (capped at the first six
analyses, `fst_index.FSTIndex.analyse`).  This script makes the choice explicit
and measures how much it matters.

    python cree_morphology/evaluation/eval_human_key_analyses.py

Arms, all on the same Plains Cree key words and the same scorer:

  a) first:      first verified analysis in lookup order (what E26 reported)
  b) any-match:  the first analysis whose split exactly equals *any* CSV
                   split printed for that word; otherwise the first analysis
  c) best-F1   : the analysis with the highest boundary F1 against the key
                   (oracle over analyses; tie-broken by exact match)

Also reported: how many words have more than one analysis, and whether those
analyses differ in their boundaries or only in their tags; and, for the 59
words with conflicting human splits, the FST scored against each source's split
separately and against either.

Outputs `results/human_key_analyses.json`.
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cree_morphology.common.fst_index import FSTIndex, TAG, boundaries, normalise  # noqa: E402
from cree_morphology.evaluation.eval_human_key import score, spans  # noqa: E402

KEY = ROOT / "data" / "human_key" / "cree_splits.csv"
OUT = ROOT / "results" / "human_key_analyses.json"
PRIORITY = {"human_explicit": 3, "human_lexical": 2, "human_paradigm": 1}


def load_rows(key: Path | None = None) -> tuple[dict[str, dict], dict[str, list[str]], dict[str, list[dict]]]:
    rows = list(csv.DictReader((key or KEY).open(encoding="utf-8")))
    plains = [r for r in rows if r["dialect"] == "Plains Cree"]
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for row in plains:
        groups[row["word"]].append(row)
    primary, variants = {}, {}
    for word, rs in groups.items():
        rs.sort(key=lambda r: (-PRIORITY.get(r["split_type"], 0),
                               r["confidence"] == "conflict"))
        primary[word] = rs[0]
        variants[word] = sorted({r["split"] for r in rs})
    return primary, variants, dict(groups)


def verified_analyses(idx: FSTIndex, word: str) -> list[dict]:
    """Every analysis whose border generation reproduces the surface exactly."""
    target = normalise(word)
    out, seen = [], set()
    for rank, (analysis, _w) in enumerate(idx.analyser.lookup(target)):
        if "Err/" in analysis:
            continue
        simple = TAG.sub("", analysis)
        for generated, _g in idx.generator.lookup(simple):
            marked = TAG.sub("", generated).replace("<", "|").replace(">", "|")
            parts = [p for p in marked.split("|") if p]
            marked = "|".join(parts)
            if not marked or marked.replace("|", "") != target:
                continue
            if marked in seen:
                continue
            seen.add(marked)
            out.append({"rank": rank, "analysis": simple, "segmented": marked,
                        "morphs": parts})
    return out


def parts_of(entry: dict) -> list[str]:
    return entry["morphs"]


def penalise(arm: dict, pred: dict[str, list[str] | None],
            primary: dict[str, dict]) -> dict:
    """Add coverage and the no-analysis-penalising recall/F1 to an arm."""
    missing = sum(len(boundaries(spans(primary[w]["split"])))
                  for w in primary if pred[w] is None)
    tp, fp, fn = arm["tp"], arm["fp"], arm["fn"] + missing
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    arm["coverage"] = round(arm["words"] / len(primary), 4)
    arm["f1_penalising_no_analysis"] = round(2 * p * r / (p + r), 4) if p + r else 0.0
    return arm


def boundary_f1(pred: list[str], gold: list[str]) -> tuple[float, bool]:
    g, f = set(boundaries(gold)), set(boundaries(pred))
    tp, fp, fn = len(g & f), len(f - g), len(g - f)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return f1, pred == gold


def main() -> int:
    primary, variants, groups = load_rows()
    idx = FSTIndex()
    analyses: dict[str, list[dict]] = {w: verified_analyses(idx, w) for w in primary}

    # Consistency with the reported E26 number
    first_pred = {w: (a[0]["morphs"] if a else None) for w, a in analyses.items()}
    mismatch = [w for w, a in analyses.items()
                if (a[0]["segmented"] if a else None)
                != (idx.analyse(w) or {}).get("segmented")]
    beyond_six = [w for w, a in analyses.items()
                  if a and idx.analyse(w) is None]

    arm_a = penalise(score(first_pred, primary), first_pred, primary)
    arm_a["no_analysis"] = len(primary) - arm_a["words"]

    any_pred, any_hit = {}, 0
    best_pred = {}
    for word, alist in analyses.items():
        if not alist:
            any_pred[word] = best_pred[word] = None
            continue
        hit = [a for a in alist if "|".join(a["morphs"]) in variants[word]]
        any_pred[word] = hit[0]["morphs"] if hit else alist[0]["morphs"]
        any_hit += bool(hit)
        gold = spans(primary[word]["split"])
        best = max(alist, key=lambda a: (boundary_f1(a["morphs"], gold),
                                         a["morphs"] == gold))
        best_pred[word] = best["morphs"]
    arm_b = penalise(score(any_pred, primary), any_pred, primary)
    arm_b["words_matching_some_human_split"] = any_hit
    arm_b["words_matching_some_human_split_rate"] = round(any_hit / len(primary), 4)
    arm_c = {"metrics": penalise(score(best_pred, primary), best_pred, primary)}

    # Multiplicity
    multi_analysis, multi_split, tag_only = 0, 0, 0
    dist_analysis, dist_split = collections.Counter(), collections.Counter()
    examples = []
    for word, alist in analyses.items():
        n_anal = len({a["analysis"] for a in alist})
        n_split = len({a["segmented"] for a in alist})
        dist_analysis[n_anal] += 1
        dist_split[n_split] += 1
        if n_anal > 1:
            multi_analysis += 1
            if n_split > 1:
                multi_split += 1
                if len(examples) < 12:
                    examples.append({
                        "word": word,
                        "human_split": primary[word]["split"],
                        "fst_splits": sorted({a["segmented"] for a in alist}),
                    })
            else:
                tag_only += 1

    # The 59 conflict words
    conflict = [w for w, v in variants.items() if len(v) > 1]
    conflict_detail = []
    for word in conflict:
        rows = groups[word]
        variant_rows = []
        for split in variants[word]:
            sources = set()
            for row in rows:
                if row["split"] == split:
                    sources.update(row["source_id"].split(";"))
            variant_rows.append({"split": split, "sources": sorted(sources)})
        conflict_detail.append({
            "word": word,
            "variants": variant_rows,
            "fst_split": ("|".join(first_pred[word]) if first_pred[word] else ""),
        })
    conf_primary = score({w: first_pred[w] for w in conflict},
                         {w: primary[w] for w in conflict})
    # best achievable across (analysis, variant) pairs: each word is credited
    # against the printed variant its analysis fits best, so this is the oracle
    # upper bound for the transducer on these words (not a deployable rule).
    conf_best = {"words": 0, "tp": 0, "fp": 0, "fn": 0, "exact": 0,
                 "chosen": {}}
    for word in conflict:
        alist = analyses[word]
        if not alist:
            continue
        scored = [(boundary_f1(a["morphs"], spans(v))[0], v, a["morphs"])
                  for v in variants[word] for a in alist]
        f1, v, morphs = max(scored, key=lambda t: t[0])
        conf_best["chosen"][word] = {"variant": v, "fst_split": "|".join(morphs),
                                    "f1": round(f1, 4)}
        g, f = set(boundaries(spans(v))), set(boundaries(morphs))
        conf_best["words"] += 1
        conf_best["tp"] += len(g & f)
        conf_best["fp"] += len(f - g)
        conf_best["fn"] += len(g - f)
        conf_best["exact"] += int("|".join(morphs) == v)
    tp, fp, fn = conf_best["tp"], conf_best["fp"], conf_best["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    conf_best_metrics = {
        "words": conf_best["words"], "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4), "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "exact_match": round(conf_best["exact"] / conf_best["words"], 4),
        "chosen": conf_best["chosen"],
    }
    conf_exact_any = sum(1 for w in conflict
                         if first_pred[w] and "|".join(first_pred[w]) in variants[w])

    # per source: every (word, source) pair scored against that source's split
    pairs = []
    for word in conflict:
        for row in groups[word]:
            for source in row["source_id"].split(";"):
                pairs.append((word, source, row["split"]))
    per_pair = collections.defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0,
                                                "exact": 0, "pairs": 0})
    for word, source, gold_split in pairs:
        pred = first_pred[word]
        d = per_pair[source]
        d["pairs"] += 1
        if pred is None:
            d["fn"] += len(boundaries(spans(gold_split)))
            continue
        g, f = set(boundaries(spans(gold_split))), set(boundaries(pred))
        d["tp"] += len(g & f)
        d["fp"] += len(f - g)
        d["fn"] += len(g - f)
        d["exact"] += int("|".join(pred) == gold_split)
    per_source = {}
    for source, d in per_pair.items():
        p = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else 0.0
        r = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else 0.0
        per_source[source] = {
            **d,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "exact_rate": round(d["exact"] / d["pairs"], 4),
        }

    # "either": does the FST reproduce *some* source's split for the word?
    either = sum(1 for w in conflict
                 if first_pred[w] and "|".join(first_pred[w]) in variants[w])

    payload = {
        "experiment": "E26b — analysis choice in the FST-vs-human-key score",
        "generated_by": "cree_morphology/evaluation/eval_human_key_analyses.py",
        "key_file": "data/human_key/cree_splits.csv",
        "plains_words": len(primary),
        "selection_rule_in_eval_human_key": (
            "first analysis in transducer lookup order that (1) is not marked "
            "Err/ and (2) regenerates the surface string exactly; lookup capped "
            "at the first six analyses; the first verified one wins."),
        "lookup_order_note": (
            "hfst lookup order is the transducer's own path order, not by length "
            "or weight; nothing in the pipeline sorts by shortest split."),
        "consistency": {
            "words_where_enumeration_and_FSTIndex_disagree": len(mismatch),
            "words_with_verified_analysis_beyond_the_six_cap": len(beyond_six),
        },
        "arms": {"first": arm_a, "any_match": arm_b, "best_f1": arm_c["metrics"]},
        "multiplicity": {
            "words": len(primary),
            "words_analysed": sum(1 for a in analyses.values() if a),
            "words_with_more_than_one_analysis": multi_analysis,
            "words_where_splits_differ": multi_split,
            "words_where_only_tags_differ": tag_only,
            "distribution_analyses_per_word": dict(sorted(dist_analysis.items())),
            "distribution_splits_per_word": dict(sorted(dist_split.items())),
            "examples": examples,
        },
        "recovered_by_uncapped_enumeration": [
            {"word": w, "human_split": primary[w]["split"],
             "fst_split": analyses[w][0]["segmented"],
             "analysis": analyses[w][0]["analysis"]}
            for w in sorted(beyond_six)],
        "conflict_words": {
            "words": len(conflict),
            "detail": conflict_detail,
            "primary_variant": conf_primary,
            "best_variant": conf_best_metrics,
            "exact_match_some_variant": either,
            "exact_match_some_variant_rate": round(either / len(conflict), 4),
            "by_source": per_source,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")

    # Report
    print(f"key words: {len(primary)}; analysed: {sum(1 for a in analyses.values() if a)}")
    print(f"consistency: {len(mismatch)} enumerate/analyse disagreements, "
          f"{len(beyond_six)} words with a verified analysis past the six cap "
          f"(FSTIndex calls these no_analysis)")
    print(f"\n{'arm':12s} {'P':>6s} {'R':>6s} {'F1':>6s} {'exact':>6s} "
          f"{'tp':>5s} {'fp':>5s} {'fn':>5s} {'n':>4s} {'cov':>5s} {'F1pen':>6s}")
    for name, arm in (("first", arm_a), ("any-match", arm_b),
                      ("best-F1", arm_c["metrics"])):
        print(f"{name:12s} {arm['precision']:6.3f} {arm['recall']:6.3f} "
              f"{arm['f1']:6.3f} {arm['exact_match']:6.3f} {arm['tp']:5d} "
              f"{arm['fp']:5d} {arm['fn']:5d} {arm['words']:4d} "
              f"{arm['coverage']:5.3f} {arm['f1_penalising_no_analysis']:6.3f}")
    print(f"words whose split equals some printed human split: {any_hit} "
          f"({any_hit / len(primary):.3f} of {len(primary)})")
    print(f"\nanalyses per word: {dict(sorted(dist_analysis.items()))}")
    print(f"splits per word:   {dict(sorted(dist_split.items()))}")
    print(f"more than one analysis: {multi_analysis}; splits differ: {multi_split}; "
          f"only tags differ: {tag_only}")
    print(f"\nconflict words: {len(conflict)}")
    for name, m in (("primary variant", conf_primary),
                    ("best variant", conf_best_metrics)):
        print(f"  {name:16s} P {m['precision']:.3f} R {m['recall']:.3f} "
              f"F1 {m['f1']:.3f} exact {m['exact_match']:.3f} "
              f"(tp {m['tp']} fp {m['fp']} fn {m['fn']}, n {m['words']})")
    print(f"  matches some variant exactly: {either}/{len(conflict)}")
    print(f"\n  {'source':16s} {'pairs':>5s} {'tp':>4s} {'fp':>4s} {'fn':>4s} "
          f"{'P':>6s} {'R':>6s} {'F1':>6s} {'exact':>6s}")
    for source, d in sorted(per_source.items(), key=lambda kv: -kv[1]["pairs"]):
        print(f"  {source:16s} {d['pairs']:5d} {d['tp']:4d} {d['fp']:4d} "
              f"{d['fn']:4d} {d['precision']:6.3f} {d['recall']:6.3f} "
              f"{d['f1']:6.3f} {d['exact_rate']:6.3f}")
    print("\nwrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
