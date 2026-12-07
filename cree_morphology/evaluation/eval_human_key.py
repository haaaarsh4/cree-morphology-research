"""Score the FST and three dictionary-free segmenters against the human key.

This is the first measurement that grades segmentation against splits printed by a
human, not against the GiellaLT transducer's own analysis.

Part (a) runs the FST on every Plains Cree word in the key. Words it cannot analyse
are reported as coverage and, in the coverage-adjusted figure, as missed
boundaries rather than silently dropped.

Part (b) trains three dictionary-free segmenters on the plain training text only
and scores them on the same words: a unigram-LM tokenizer, standard BPE with 1,000
merges, and a random cut whose boundary rate comes from the unigram model.

Boundary precision, recall and F1 are micro-averaged over words; 95% intervals are
percentile bootstrap over words (2,000 resamples, seed 17). The sample is small, so
the intervals are wide.

    python cree_morphology/evaluation/eval_human_key.py
"""
from __future__ import annotations

import collections
import csv
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cree_morphology.common.fst_index import FSTIndex, boundaries, boundary_offsets  # noqa: E402
from cree_morphology.tokenization.tokenizer_experiment import learn_bpe, encode, words_of, read_rows  # noqa: E402
from cree_morphology.tokenization.unsupervised_structure import unigram_lm, _viterbi  # noqa: E402

KEY = ROOT / "data" / "human_key" / "cree_splits.csv"
OUT = ROOT / "results" / "human_key_eval.json"
DISAGREE = ROOT / "data" / "human_key" / "fst_disagreements.csv"
PRIORITY = {"human_explicit": 3, "human_lexical": 2, "human_paradigm": 1}
BOOTSTRAP = 2000
SEED = 17


def load_key() -> tuple[dict[str, dict], dict[str, list[str]]]:
    """word -> primary row, plus every distinct split per word (conflicts)."""
    rows = list(csv.DictReader(KEY.open(encoding="utf-8")))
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
    return primary, variants


def spans(split: str) -> list[str]:
    return split.split("|")


def score(pred_parts: dict[str, list[str] | None],
          primary: dict[str, dict]) -> dict:
    """Micro boundary P/R/F1 plus exact match over the words scored."""
    tp = fp = fn = exact = scored = 0
    split_words = exact_split = 0
    for word, row in primary.items():
        parts = pred_parts.get(word)
        if parts is None:
            continue
        scored += 1
        gold = set(boundaries(spans(row["split"])))
        found = set(boundaries(parts))
        tp += len(gold & found)
        fp += len(found - gold)
        fn += len(gold - found)
        same = [p for p in parts] == spans(row["split"])
        exact += int(same)
        if gold:
            split_words += 1
            exact_split += int(same)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"words": scored, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "exact_match": round(exact / scored, 4) if scored else None,
            "words_with_boundary": split_words,
            "exact_match_on_boundary_words":
                round(exact_split / split_words, 4) if split_words else None}


def bootstrap_ci(pred_parts: dict[str, list[str] | None],
                 primary: dict[str, dict], reps: int = BOOTSTRAP) -> dict:
    words = [w for w in primary if pred_parts.get(w) is not None]
    if len(words) < 2:
        return {}
    gold = {w: set(boundaries(spans(primary[w]["split"]))) for w in words}
    found = {w: set(boundaries(pred_parts[w])) for w in words}
    rng = random.Random(SEED)
    f1s = []
    for _ in range(reps):
        sample = [rng.choice(words) for _ in words]
        tp = sum(len(gold[w] & found[w]) for w in sample)
        fp = sum(len(found[w] - gold[w]) for w in sample)
        fn = sum(len(gold[w] - found[w]) for w in sample)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    f1s.sort()
    lo = f1s[int(0.025 * reps)]
    hi = f1s[int(0.975 * reps) - 1]
    return {"f1_ci95": [round(lo, 4), round(hi, 4)],
            "bootstrap_reps": reps, "seed": SEED}


# arms

def fst_arm(primary: dict[str, dict]) -> dict:
    idx = FSTIndex()
    pred: dict[str, list[str] | None] = {}
    fst_split: dict[str, str] = {}
    for word in primary:
        found = idx.analyse(word)
        if not found:
            pred[word] = None
            continue
        fst_split[word] = found["segmented"]
        pred[word] = found["morphs"]
    res = score(pred, primary)
    res["coverage"] = round(res["words"] / len(primary), 4)
    res["lookups"] = len(primary)
    res["no_analysis"] = len(primary) - res["words"]
    # coverage-adjusted: an unanalysable word counts as missing all its boundaries
    tp = res["tp"]
    fn = res["fn"] + sum(len(boundaries(spans(primary[w]["split"])))
                         for w in primary if pred[w] is None)
    p = tp / (tp + res["fp"]) if tp + res["fp"] else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    res["recall_penalising_no_analysis"] = round(r, 4)
    res["f1_penalising_no_analysis"] = round(
        2 * p * r / (p + r), 4) if p + r else 0.0
    return {"metrics": res, "pred": pred, "fst_split": fst_split,
            "counters": dict(idx.stats)}


def train_types(max_types: int = 60000) -> collections.Counter:
    counts = collections.Counter(words_of(read_rows(ROOT / "data/lm_train.jsonl")))
    return collections.Counter({w: c for w, c in counts.most_common(max_types)
                                if len(w) <= 24})


def unigram_arm(primary: dict[str, dict], types: collections.Counter) -> tuple[dict, dict]:
    _seg, logp, _vocab = unigram_lm(types, 1000)
    pred = {w: _viterbi(w, logp, 0.0, 10) for w in primary}
    stats = score(pred, primary)
    stats.update(bootstrap_ci(pred, primary))
    return {"metrics": stats, "pred": pred}, logp


def bpe_arm(primary: dict[str, dict], types: collections.Counter) -> dict:
    merges = learn_bpe(types, 1000, barrier=False)
    rank = {pair: i for i, pair in enumerate(merges)}
    pred = {w: encode(w, rank) for w in primary}
    stats = score(pred, primary)
    stats.update(bootstrap_ci(pred, primary))
    return {"metrics": stats, "pred": pred, "merges": len(merges)}


def random_arm(primary: dict[str, dict], p_cut: float) -> dict:
    rng = random.Random(SEED)
    pred: dict[str, list[str]] = {}
    for word in primary:
        cuts = [i for i in range(1, len(word)) if rng.random() < p_cut]
        parts, prev = [], 0
        for i in cuts:
            parts.append(word[prev:i])
            prev = i
        parts.append(word[prev:])
        pred[word] = [p for p in parts if p]
    stats = score(pred, primary)
    stats.update(bootstrap_ci(pred, primary))
    return {"metrics": stats, "pred": pred, "p_cut": round(p_cut, 4)}


def main() -> int:
    primary, variants = load_key()
    print(f"Plains Cree keys: {len(primary)} words "
          f"({sum(1 for v in variants.values() if len(v) > 1)} with conflicting splits)")

    fst = fst_arm(primary)
    print("FST:", fst["metrics"])

    types = train_types()
    print(f"training types for the dictionary-free arms: {len(types):,}")
    uni, logp = unigram_arm(primary, types)
    print("unigram-LM:", uni["metrics"])

    # Boundary rate of the unigram model on the training types: the random
    # baseline's cut probability.  It comes from the training text, never from
    # the human key, so the baseline is not tuned on what it is scored against.
    sample = list(types)[:5000]
    cuts = sum(len(_viterbi(w, logp, 0.0, 10)) - 1 for w in sample)
    slots = sum(len(w) - 1 for w in sample)
    p_cut = cuts / slots if slots else 0.25
    rnd = random_arm(primary, p_cut)
    print("random-cut:", rnd["metrics"])

    bpe = bpe_arm(primary, types)
    print("BPE:", bpe["metrics"])

    # FST by source: Okimāsis alone vs the ALTLab-authored papers
    by_source: dict[str, list[str]] = collections.defaultdict(list)
    for word, row in primary.items():
        for s in row["source_id"].split(";"):
            by_source[s].append(word)
    source_rows = {}
    for source, words in sorted(by_source.items(), key=lambda kv: -len(kv[1])):
        if len(words) < 5:
            continue
        sub = {w: primary[w] for w in words}
        source_rows[source] = {**score({w: fst["pred"][w] for w in words}, sub),
                               "words": len(words)}
    okimasis = sorted({w for w, r in primary.items()
                       if "OKIMASIS" in r["source_id"]})
    altlab = sorted({w for w, r in primary.items()
                     if any(s in r["source_id"] for s in
                            ("HARRIGAN2017", "ARPPE2019", "SNOEK2014",
                             "SCHMIRLER2020"))})
    subset = {}
    for name, words in (("okimasis_only", okimasis), ("altlab_papers_only", altlab)):
        if words:
            sub = {w: primary[w] for w in words}
            subset[name] = {**score({w: fst["pred"][w] for w in words}, sub),
                            **bootstrap_ci({w: fst["pred"][w] for w in words}, sub)}

    # every disagreement
    disagreements = []
    for word, row in sorted(primary.items()):
        parts = fst["pred"][word]
        gold = set(boundaries(spans(row["split"])))
        if parts is None:
            disagreements.append({
                "word": word, "human_split": row["split"], "fst_split": "",
                "source_id": row["source_id"], "split_type": row["split_type"],
                "missing_boundaries": len(gold), "extra_boundaries": 0,
                "kind": "no_analysis"})
            continue
        found = set(boundaries(parts))
        if found != gold:
            disagreements.append({
                "word": word, "human_split": row["split"],
                "fst_split": fst["fst_split"][word], "source_id": row["source_id"],
                "split_type": row["split_type"],
                "missing_boundaries": len(gold - found),
                "extra_boundaries": len(found - gold),
                "kind": "different_boundaries"})
    DISAGREE.parent.mkdir(parents=True, exist_ok=True)
    with DISAGREE.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(disagreements[0]) if disagreements else
                           ["word", "human_split", "fst_split", "source_id",
                            "split_type", "missing_boundaries",
                            "extra_boundaries", "kind"])
        w.writeheader()
        w.writerows(disagreements)

    # agreement on the conflict words, against each variant
    conflict_detail = []
    for word, splits in sorted(variants.items()):
        if len(splits) < 2:
            continue
        parts = fst["pred"].get(word)
        conflict_detail.append({
            "word": word,
            "human_splits": splits,
            "fst_split": fst["fst_split"].get(word, ""),
            "matches_any": bool(parts) and "|".join(parts) in splits,
        })

    # FST agreement by how many morphemes the human split has: claim B's buckets
    # were assigned from FST segmentation, so this is the number that says how
    # much of the partition a different key could move.
    by_count: dict[str, dict] = {}
    for k in (1, 2, 3, 4):
        words = [w for w, r in primary.items()
                 if (len(spans(r["split"])) >= 4 if k == 4
                     else len(spans(r["split"])) == k)]
        if not words:
            continue
        sub = {w: primary[w] for w in words}
        preds = {w: fst["pred"][w] for w in words}
        s = score(preds, sub)
        s["human_morphemes"] = "4+" if k == 4 else str(k)
        s["coverage"] = round(s["words"] / len(words), 4)
        by_count[s["human_morphemes"]] = s

    payload = {
        "experiment": "E26 human key — independent boundary evaluation",
        "generated_by": "cree_morphology/evaluation/eval_human_key.py",
        "key": {
            "file": "data/human_key/cree_splits.csv",
            "plains_words": len(primary),
            "words_with_boundaries":
                sum(1 for r in primary.values() if "|" in r["split"]),
            "conflicting_words": sum(1 for v in variants.values() if len(v) > 1),
            "note": ("903 rows in the file; the Plains Cree rows cover "
                     f"{len(primary)} distinct words. Woods Cree and Swampy Cree "
                     "rows are excluded from every number here."),
        },
        "fst": fst["metrics"],
        "fst_counters": fst["counters"],
        "fst_by_human_morpheme_count": by_count,
        "fst_by_source": source_rows,
        "fst_subsets": subset,
        "baselines": {
            "unigram_lm_1000": uni["metrics"],
            "bpe_1000": bpe["metrics"],
            "random_cut": {**rnd["metrics"], "p_cut": rnd["p_cut"]},
        },
        "disagreements": {
            "count": len(disagreements),
            "no_analysis": sum(1 for d in disagreements if d["kind"] == "no_analysis"),
            "file": "data/human_key/fst_disagreements.csv",
        },
        "conflict_words_vs_fst": conflict_detail,
        "caveats": [
            "The Plains Cree sample is %d distinct words, of which "
            "%d contain at least one boundary. This is small; the bootstrap "
            "intervals are wide and are reported with every baseline." % (
                len(primary), sum(1 for r in primary.values() if "|" in r["split"])),
            "Most contributing sources (Okimasis, Harrigan, Arppe, Schmirler, "
            "Snoek) belong to the transducer's lineage; only the Meet Cree and "
            "Oxford rows are independent of it. E27 ("
            "cree_morphology/evaluation/eval_human_key_split.py) reports the independent subset "
            "separately.",
            "The human splits are surface splits. Where an author's morphemes "
            "need an unprinted morphophonemic step, the row was dropped at build "
            "time, so the key is biased towards regular, transparent forms.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")

    print("\n== summary (Plains Cree, n=%d words) ==" % len(primary))
    print(f"{'arm':22s} {'P':>6s} {'R':>6s} {'F1':>6s} {'exact':>7s} {'n':>5s}")
    for name, stats in (("FST", fst["metrics"]), ("unigram-LM 1k", uni["metrics"]),
                        ("BPE 1k", bpe["metrics"]), ("random cut", rnd["metrics"])):
        print(f"{name:22s} {stats['precision']:6.3f} {stats['recall']:6.3f} "
              f"{stats['f1']:6.3f} {stats['exact_match'] or 0:7.3f} "
              f"{stats.get('exact_match_on_boundary_words') or 0:7.3f} {stats['words']:5d}")
    print(f"\nFST coverage {fst['metrics']['coverage']:.3f}; "
          f"{len(disagreements)} disagreements written to "
          f"{DISAGREE.relative_to(ROOT)}")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
