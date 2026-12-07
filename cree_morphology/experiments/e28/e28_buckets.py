"""E28 Question B: raw-count buckets and per-bucket bits per character.

No FST is used to build the buckets.  For each benchmark item the ending is the
longest suffix of length 2-6 that occurs >=50 times in the training types and
leaves a stem of >=2 characters; the stem is the remainder.  A stem is unseen
if that exact string never occurs as a training type.

    python cree_morphology/experiments/e28/e28_buckets.py

Outputs `results/e28_buckets.json`.
"""
from __future__ import annotations

import collections
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
RESULTS = ROOT / "results"
OUT = RESULTS / "e28_buckets.json"
SEEDS = range(10)
ARMS = ["bpe", "unigram", "induced_fert", "barrier_unigram", "morfessor",
        "position", "unigram_sample", "paradigm"]


def train_counts():
    c = collections.Counter()
    with (ROOT / "data/lm_train.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for raw in json.loads(line)["text"].split():
                w = CLEAN.sub("", raw).lower()
                if len(w) > 1:
                    c[w] += 1
    return c


def main() -> int:
    counts = train_counts()
    ending = collections.Counter()
    for w, n in counts.items():
        for k in range(1, min(7, len(w) - 2) + 1):
            ending[w[-k:]] += n
    bench = [json.loads(line)["word"] for line in
             (ROOT / "data/gold/gold_heldout_benchmark.jsonl").open(encoding="utf-8")
             if line.strip()]
    buckets = {}
    for w in bench:
        end = None
        for k in range(min(6, len(w) - 2), 1, -1):
            s = w[-k:]
            if ending[s] >= 50:
                end = s
                break
        if end is None:
            end = w[-2:]
        stem = w[:-len(end)]
        unseen = stem not in counts
        known = ending[end] >= 50
        if unseen and known:
            b = "A_unseen_stem_known_ending"
        elif unseen:
            b = "B_unseen_stem_unknown_ending"
        else:
            b = "C_seen_stem"
        buckets[w] = {"bucket": b, "stem": stem, "ending": end,
                      "stem_count": counts.get(stem, 0),
                      "ending_count": ending[end]}

    sizes = collections.Counter(v["bucket"] for v in buckets.values())

    def ttest(a, b):
        if len(a) < 2:
            return None
        d = np.array(a) - np.array(b)
        if np.allclose(d, 0):
            return {"mean_diff": 0.0, "t": None, "p": None}
        t, p = stats.ttest_rel(a, b)
        return {"mean_diff": round(float(np.mean(d)), 4),
                "t": round(float(t), 3), "p": round(float(p), 5),
                "n": len(a)}

    out = {"bucket_sizes": dict(sizes), "total": len(bench),
           "definition": "ending: longest suffix len 2-6 with count>=50 and stem>=2; "
                         "unseen stem: stem string absent from training types",
           "arms": {}}
    for arm in ARMS:
        rows = []
        for seed in SEEDS:
            p = RESULTS / "e28_lm" / f"{arm}_s{seed}.json"
            if not p.exists():
                continue
            rows.append(json.loads(p.read_text(encoding="utf-8"))["benchmark"])
        if not rows:
            out["arms"][arm] = {"status": "missing"}
            continue
        per_bucket = {}
        for b in sizes:
            vals = []
            for run in rows:
                xs = [r["bpc"] for r in run if buckets[r["word"]]["bucket"] == b]
                vals.append(statistics.fmean(xs) if xs else None)
            vals = [v for v in vals if v is not None]
            per_bucket[b] = {"seeds": [round(v, 4) for v in vals],
                             "mean": round(statistics.fmean(vals), 4),
                             "n_items": sizes[b]}
        out["arms"][arm] = per_bucket

    # Paired comparisons against BPE by seed, for bucket A and overall.
    out["vs_bpe"] = {}
    for arm in ARMS:
        if arm == "bpe" or "status" in out["arms"][arm]:
            continue
        comp = {}
        for b in list(sizes) + ["all"]:
            if b == "all":
                def vals(a):
                    return [statistics.fmean(r["bpc"] for r in run)
                            for run in _runs(a)]
            else:
                def vals(a):
                    return [statistics.fmean(r["bpc"] for r in run
                                             if buckets[r["word"]]["bucket"] == b)
                            for run in _runs(a)]
            comp[b] = ttest(vals(arm), vals("bpe"))
        # A vs C within the same arm.
        a = [statistics.fmean(r["bpc"] for r in run
                              if buckets[r["word"]]["bucket"] ==
                              "A_unseen_stem_known_ending") for run in _runs(arm)]
        c = [statistics.fmean(r["bpc"] for r in run
                              if buckets[r["word"]]["bucket"] == "C_seen_stem")
             for run in _runs(arm)]
        comp["A_minus_C_within_arm"] = ttest(a, c)
        out["vs_bpe"][arm] = comp

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps({"sizes": dict(sizes), "arms": {
        a: ({k: v["mean"] for k, v in d.items()} if "status" not in d else d)
        for a, d in out["arms"].items()},
        "vs_bpe": out["vs_bpe"]}, indent=2))
    return 0


def _runs(arm):
    rows = []
    for seed in SEEDS:
        p = RESULTS / "e28_lm" / f"{arm}_s{seed}.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8"))["benchmark"])
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
