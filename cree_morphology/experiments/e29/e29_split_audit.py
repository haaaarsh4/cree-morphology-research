#!/usr/bin/env python
"""E29 Step 1: data audit before any plan is rebuilt.

Answers, from artefacts that already exist (no model is trained here):

  1. what the Cree split sheet contains, how many words/stems/endings/combinations
     it supports, and how big a held-out-combination test can be;
  2. how the old dev/test split relates to the sheet, and whether E28's
     "bucket A is easier than bucket C" result is a stem effect or a frequency
     effect;
  3. what the two new splits contain, and how much of the training text has to be
     removed for the held-out words to be genuinely held out.

Word-level work uses the **Plains Cree** rows only, because the dev/test split and
the independent subset live there (the sheet also holds Woods and Swampy rows,
which are counted in the inventory and never pooled).

Nothing here uses an FST, a dictionary or a segmentation model: the splits are
read off the human sheet, which is ground truth for grading, not an input to any
method.

    python cree_morphology/experiments/e29/e29_split_audit.py

Outputs `results/e29_split_audit.json`.
"""
from __future__ import annotations

import collections
import json
import random
import re
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
KEY = ROOT / "data" / "human_key" / "cree_splits_v1.csv"
BENCH = ROOT / "data" / "gold" / "gold_heldout_benchmark.jsonl"
LM_TRAIN = ROOT / "data" / "lm_train.jsonl"
LM_TEST = ROOT / "data" / "lm_test.jsonl"
OUT = ROOT / "results" / "e29_split_audit.json"

CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
DEV_SIZE = 100
SEED = 23
LINEAGE = {"OKIMASIS_TEXT", "OKIMASIS_WORKBOOK", "SNOEK2014", "HARRIGAN2017",
           "SCHMIRLER2020", "ARPPE2019"}
ARMS = ["bpe", "paradigm", "morfessor", "unigram"]


def norm(w: str) -> str:
    return CLEAN.sub("", w).lower()


def train_counts() -> collections.Counter:
    c = collections.Counter()
    with LM_TRAIN.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for raw in json.loads(line)["text"].split():
                w = norm(raw)
                if len(w) > 1:
                    c[w] += 1
    return c


def bench_words() -> list[str]:
    out = []
    with BENCH.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line)["word"])
    return out


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 4:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    return round(float((rx * ry).sum() / den), 4) if den else None


def bucket_of(word: str, counts: collections.Counter,
              ending: collections.Counter) -> dict:
    """E28's rule, verbatim: longest suffix len 2-6 with count>=50, stem>=2."""
    end = None
    for k in range(min(6, len(word) - 2), 1, -1):
        s = word[-k:]
        if ending[s] >= 50:
            end = s
            break
    if end is None:
        end = word[-2:]
    stem = word[: -len(end)]
    unseen = stem not in counts
    known = ending[end] >= 50
    b = ("A_unseen_stem_known_ending" if unseen and known else
         "B_unseen_stem_unknown_ending" if unseen else "C_seen_stem")
    return {"bucket": b, "stem": stem, "ending": end,
            "stem_count": counts.get(stem, 0), "ending_count": ending[end]}


def bench_bpc() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for arm in ARMS:
        vals: dict[str, list[float]] = collections.defaultdict(list)
        for seed in range(10):
            p = ROOT / "results" / "e28_lm" / f"{arm}_s{seed}.json"
            if not p.exists():
                continue
            for r in json.loads(p.read_text(encoding="utf-8"))["benchmark"]:
                vals[r["word"]].append(r["bpc"])
        if vals:
            out[arm] = {w: statistics.fmean(v) for w, v in vals.items()}
    return out


def composable(stem: str, allowed: set[str]) -> int:
    """Max number of >=3-character attested pieces the stem splits into, or 0."""
    n = len(stem)
    dp = [-1] * (n + 1)
    dp[0] = 0
    for i in range(n):
        if dp[i] < 0:
            continue
        for j in range(i + 3, min(n, i + 12) + 1):
            if stem[i:j] in allowed and dp[j] < dp[i] + 1:
                dp[j] = dp[i] + 1
    return max(0, dp[n])


def text_overlap(words: set[str]) -> dict:
    """How much of the training text contains these surface forms."""
    normed = {norm(w) for w in words}
    sentences = hits = tokens = 0
    with LM_TRAIN.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            sentences += 1
            ws = [norm(x) for x in json.loads(line)["text"].split()]
            n = sum(1 for w in ws if w in normed)
            if n:
                hits += 1
                tokens += n
    return {"training_sentences": sentences, "sentences_containing": hits,
            "tokens_containing": tokens,
            "share_of_sentences": round(hits / sentences, 4) if sentences else None}


def main() -> int:
    rows_all = S.load_key(KEY)
    rows = [r for r in rows_all if r["dialect"] == "Plains Cree"]
    words = sorted({norm(r["word"]) for r in rows})
    by_word: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_word[norm(r["word"])].append(r)

    # 1. Inventory
    src = collections.Counter()
    for r in rows_all:
        for s in r["source_id"].split(";"):
            if s:
                src[s] += 1
    dialects = collections.Counter(r["dialect"] or "(blank)" for r in rows_all)
    split_types = collections.Counter(r["split_type"] or "(blank)" for r in rows)
    confidence = collections.Counter(r["confidence"] or "(blank)" for r in rows)
    lineage_words = [w for w in words
                     if all(s in LINEAGE for row in by_word[w]
                            for s in row["source_id"].split(";") if s)]
    independent = [w for w in words if w not in set(lineage_words)]

    # 2. Morphology from the human splits
    pairs = S.pair_rows(rows)
    stems = {p["stem"] for p in pairs}
    endings = {p["ending"] for p in pairs}
    combos = {(p["stem"], p["ending"]) for p in pairs}
    per_stem = collections.Counter(p["stem"] for p in pairs)
    per_ending = collections.Counter(p["ending"] for p in pairs)
    recomb_candidates = [p for p in pairs if per_stem[p["stem"]] >= 2
                         and per_ending[p["ending"]] >= 2]

    # 3. Old split and leakage against the training text
    dev = set(random.Random(SEED).sample(words, DEV_SIZE))
    old_test = [w for w in words if w not in dev]
    indep_test = [w for w in independent if w not in dev]
    counts = train_counts()
    ending_counts = collections.Counter()
    for w, n in counts.items():
        for k in range(1, min(7, len(w) - 2) + 1):
            ending_counts[w[-k:]] += n

    test_surface = sum(1 for w in old_test if counts.get(w, 0) > 0)
    test_stem_rows = test_stem_seen = 0
    for w in old_test:
        for r in by_word[w]:
            parts = S.split_parts(r["split"])
            if parts is None:
                continue
            test_stem_rows += 1
            if counts.get(parts[0], 0) > 0:
                test_stem_seen += 1

    bench = bench_words()
    buckets = {w: bucket_of(w, counts, ending_counts) for w in bench}
    sizes = collections.Counter(v["bucket"] for v in buckets.values())
    bpc = bench_bpc()

    def mean_bpc(arm: str, pred) -> float | None:
        if arm not in bpc:
            return None
        xs = [bpc[arm][w] for w, b in buckets.items() if pred(b)]
        return round(statistics.fmean(xs), 4) if xs else None

    # Is a bucket-A stem really unseen, or a concatenation of attested pieces?
    sub = collections.Counter()
    for w in counts:
        seen = set()
        for i in range(len(w)):
            for j in range(i + 3, min(len(w), i + 12) + 1):
                seen.add(w[i:j])
        for s in seen:
            sub[s] += 1
    allowed = {s for s, c in sub.items() if c >= 5}
    a_words = [w for w, b in buckets.items() if b["bucket"].startswith("A")]
    pieces = {w: composable(buckets[w]["stem"], allowed) for w in a_words}
    a_share = (round(sum(1 for v in pieces.values() if v >= 2) / len(a_words), 4)
               if a_words else None)

    diag = {}
    for arm in ("bpe", "paradigm"):
        if arm not in bpc:
            continue
        a = a_words
        c = [w for w, b in buckets.items() if b["bucket"] == "C_seen_stem"]
        edges = np.quantile([buckets[w]["ending_count"] for w in buckets],
                            np.linspace(0, 1, 11))
        c_by_bin: dict[int, list[float]] = collections.defaultdict(list)
        for w in c:
            k = int(np.searchsorted(edges, buckets[w]["ending_count"]) - 1)
            c_by_bin[max(0, min(9, k))].append(bpc[arm][w])
        diffs = []
        for w in a:
            k = int(np.searchsorted(edges, buckets[w]["ending_count"]) - 1)
            k = max(0, min(9, k))
            if c_by_bin[k]:
                diffs.append(bpc[arm][w] - statistics.fmean(c_by_bin[k]))
        within_c = [(buckets[w]["stem_count"], bpc[arm][w]) for w in c]
        diag[arm] = {
            "mean_bpc_A": mean_bpc(arm, lambda b: b["bucket"].startswith("A")),
            "mean_bpc_C": mean_bpc(arm, lambda b: b["bucket"] == "C_seen_stem"),
            "matched_A_minus_C": round(statistics.fmean(diffs), 4) if diffs else None,
            "matched_pairs": len(diffs),
            "spearman_log_stem_count_vs_bpc_within_C": spearman(
                [np.log1p(s) for s, _ in within_c], [x for _, x in within_c]),
        }

    # 4. The two new splits
    recomb = S.build_recomb(pairs)
    stemhold = S.build_stemhold(pairs)
    S.check_recomb(recomb)
    S.check_stemhold(stemhold)
    r_words = {p["word"] for p in recomb["test"]}
    s_words = {p["word"] for p in stemhold["test"]}

    out = {
        "key": {"path": str(KEY.relative_to(ROOT)), "rows": len(rows_all),
                "plains_rows": len(rows), "distinct_words": len(words),
                "columns": list(rows_all[0].keys()),
                "sources": dict(src.most_common()),
                "dialects": dict(dialects), "split_types": dict(split_types),
                "confidence": dict(confidence),
                "fst_lineage_words": len(lineage_words),
                "independent_words": len(independent)},
        "morphology": {
            "rows_with_a_split": len(pairs),
            "distinct_stems": len(stems), "distinct_endings": len(endings),
            "distinct_combinations": len(combos),
            "mean_chunks_per_word": round(statistics.fmean(p["n_chunks"] for p in pairs), 2),
            "stems_with_2plus_endings": sum(1 for s, n in per_stem.items() if n >= 2),
            "endings_with_2plus_stems": sum(1 for e, n in per_ending.items() if n >= 2),
            "endings_with_3plus_stems": sum(1 for e, n in per_ending.items() if n >= 3),
            "recombinable_rows": len(recomb_candidates),
            "top_endings": dict(per_ending.most_common(12)),
        },
        "old_split": {
            "dev": len(dev), "test": len(old_test),
            "independent_total": len(independent),
            "independent_in_test": len(indep_test),
            "test_words_whose_surface_form_is_a_training_type": test_surface,
            "test_stem_rows": test_stem_rows,
            "test_stem_rows_with_seen_stem": test_stem_seen,
        },
        "bucket_diagnosis": {
            "sizes": dict(sizes),
            "a_items": len(a_words),
            "a_stems_composable_from_seen_substrings": a_share,
            "a_stem_pieces_histogram": dict(collections.Counter(pieces.values())),
            "by_arm": diag,
        },
        "new_splits": {
            "recomb": {
                "definition": "held-out combinations; stem and ending each attested in training",
                "candidate_rows": recomb["candidates"],
                "held_out_rows": recomb["held_out"],
                "usable_rows": len(recomb["test"]),
                "dropped_unusable": recomb["dropped_unusable"],
                "distinct_test_words": len(r_words),
                "endings_in_test": len({p["ending"] for p in recomb["test"]}),
                "stems_in_test": len({p["stem"] for p in recomb["test"]}),
                "largest_ending_groups": dict(collections.Counter(
                    p["ending"] for p in recomb["test"]).most_common(8)),
                "text_overlap": text_overlap(r_words),
                "words": sorted(r_words),
            },
            "stemhold": {
                "definition": "stems absent from training; their endings attested elsewhere",
                "held_out_stems": len(stemhold["held_stems"]),
                "usable_rows": len(stemhold["test"]),
                "dropped_unusable": stemhold["dropped_unusable"],
                "distinct_test_words": len(s_words),
                "text_overlap": text_overlap(s_words),
                "words": sorted(s_words),
            },
        },
        "floor": {},
    }
    try:
        from scipy import stats as st
        for m in (6, 8):
            tcrit = float(st.t.ppf(1 - 0.05 / (2 * m), 9))
            out["floor"][f"m={m}"] = {
                "t_crit_df9": round(tcrit, 3),
                "abs_delta_at_se_0.005": round(tcrit * 0.005, 4),
                "abs_delta_at_se_0.008": round(tcrit * 0.008, 4),
            }
    except Exception:
        out["floor"] = {"status": "PENDING: scipy unavailable"}

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "new_splits"},
                     indent=2, ensure_ascii=False))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "words"}
                      for k, v in out["new_splits"].items()},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
