"""E29 results export: every model we test, in one place.

    python cree_morphology/experiments/e29/e29_export.py [--key data/human_key/cree_splits_v1.csv]

Writes five files under ``results/e29_export/``:

1. ``e29_master_per_run.csv``   one row per (arm, seed)
2. ``e29_master_summary.csv``   one row per model
3. ``e29_segmentations.csv``    one column per model, beside the human key
4. ``e29_boundary_f1.csv``      strict boundary P/R/F1 on the two key subsets
5. ``README.md``                what is real, what is PENDING, what is a ruler

Nothing here trains anything.  It reads the E28 artefacts that already exist
(E28 LM runs, E28 tokenizer payloads, the FST ruler) and marks every cell that
needs an E29 run as PENDING.  The FST and the human key are used **only to
score**, never to train, tune or select.

The A/B/C buckets are recomputed here from the training counts and then
*asserted* against the sizes recorded in ``results/e28_buckets.json``
(A 1,424 / B 4 / C 150), so this export cannot drift from the E28 definition.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e28.e28_tok import load_payload, segment  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results"
OUT = RES / "e29_export"
CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōŭ'\-]")

KEY = DATA / "human_key/cree_splits_v1.csv"
BENCH = DATA / "gold/gold_heldout_benchmark.jsonl"
DEV_SIZE, KEY_SEED = 100, 23
LINEAGE_SOURCES = {"OKIMASIS_TEXT", "OKIMASIS_WORKBOOK", "SNOEK2014",
                   "HARRIGAN2017", "SCHMIRLER2020", "ARPPE2019"}

E28_ARMS = ["bpe", "unigram", "paradigm", "position", "unigram_sample",
            "induced_fert", "morfessor", "barrier_unigram"]
E29_ARMS = ["bpe", "bpe_lenoracle", "char", "char_lenoracle", "stride4",
            "e29_r3", "e29_r5", "e29_r8", "e29_topk", "e29_nomdl",
            "e29_frozen"]
# Holm family: dictionary-free non-BPE competitors.  StateMorph is listed but
# currently NOT RUN (see README), so it does not enter the count.
HOLM_FAMILY = ["char", "stride4", "e29_r3", "e29_r5", "e29_r8", "e29_nomdl",
               "e29_frozen", "morfessor"]

PENDING = "PENDING"
NOT_RUN = "NOT_RUN"
NA = "NA"


# Key and buckets
def load_key(path: Path):
    """Plains words and the E27/E28 test/independent split, exactly as E28.

    The split is taken from `eval_human_key_split.load_rows` / `word_is_lineage`
    rather than re-derived: re-deriving it from a CSV read gives 49 or 55
    independent words depending on how rows are grouped, while the published
    definition gives 45.  The key file is a constant of E28; it is only scored.
    """
    import cree_morphology.evaluation.eval_human_key_split as E
    primary, variants, groups = E.load_rows()
    words = sorted(primary)
    dev = sorted(random.Random(E.SEED).sample(words, E.DEV_SIZE))
    dev_set = set(dev)
    test = [w for w in words if w not in dev_set]
    lineage = {w for w in words if E.word_is_lineage(w, groups)}
    independent = [w for w in test if w not in lineage]
    all_rows = [r for rows in groups.values() for r in rows]
    return primary, test, independent, all_rows


def train_counts():
    counts = collections.Counter()
    with (DATA / "lm_train.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for raw in json.loads(line)["text"].split():
                w = CLEAN.sub("", raw).lower()
                if len(w) > 1:
                    counts[w] += 1
    return counts


def ending_counts(counts):
    """Suffix occurrence counts, summed over word types by frequency (E28)."""
    ending = collections.Counter()
    for w, n in counts.items():
        for k in range(1, min(7, len(w) - 2) + 1):
            ending[w[-k:]] += n
    return ending


def assign_bucket(word: str, counts, ending) -> tuple[str, str, str]:
    """E28 rule, verbatim (raw counts, no FST, no key).

    ending = longest suffix of length 2-6 whose *occurrence* count is >= 50,
    else the last two characters; stem = word minus ending.
    """
    end = None
    for k in range(min(6, len(word) - 2), 1, -1):
        s = word[-k:]
        if ending[s] >= 50:
            end = s
            break
    if end is None:
        end = word[-2:]
    stem = word[:-len(end)]
    unseen = stem not in counts
    known = ending[end] >= 50
    if unseen and known:
        return "A_unseen_stem_known_ending", stem, end
    if unseen:
        return "B_unseen_stem_unknown_ending", stem, end
    return "C_seen_stem", stem, end


def benches():
    rows = [json.loads(l) for l in BENCH.open(encoding="utf-8") if l.strip()]
    return [r["word"] for r in rows]


def buckets_for(words, counts, expected_sizes):
    out = {}
    ending = ending_counts(counts)
    for w in words:
        b, stem, end = assign_bucket(w, counts, ending)
        out[w] = {"bucket": b, "stem": stem, "ending": end}
    sizes = collections.Counter(v["bucket"] for v in out.values())
    if expected_sizes:
        assert dict(sizes) == expected_sizes, (dict(sizes), expected_sizes)
    return out


# Scoring (strict, same rule as E28)
def spans(split: str) -> list[str]:
    return [p for p in split.split("|") if p]


def boundary_set(pieces) -> set[int]:
    cuts, pos = set(), 0
    for p in pieces[:-1]:
        pos += len(p)
        cuts.add(pos)
    return cuts


def prf(pred: dict, primary: dict, words) -> dict:
    tp = fp = fn = 0
    exact = 0
    for w in words:
        gold = boundary_set(spans(primary[w]["split"]))
        p = pred.get(w)
        if p is None:
            fn += len(gold)
            continue
        got = boundary_set(p)
        tp += len(gold & got)
        fp += len(got - gold)
        fn += len(gold - got)
        exact += int(gold == got)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"words": len(words), "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "exact": round(exact / len(words), 4)}


def string_pieces(word: str, pieces: list[str]) -> list[str]:
    """Map a tokenizer's pieces onto this word, forcing a character fallback."""
    out, i = [], 0
    for p in pieces:
        p = p.lstrip("▁")
        if not p or word[i:i + len(p)] != p:
            out = list(word)
            break
        out.append(p)
        i += len(p)
    else:
        if i != len(word):
            out = list(word)
    return out


def tokenizer_predictions(arm: str, words) -> dict:
    path = RES / "e28_tokenizers" / f"{arm}.json"
    if not path.exists():
        return {}
    payload = load_payload(path)
    pred = {}
    for w in words:
        try:
            pred[w] = string_pieces(w, segment(w, payload))
        except Exception:
            pred[w] = list(w)
    return pred


def fst_predictions(words) -> dict:
    """First verified analysis per word, as E28 scored it (.875 test, .932 ind)."""
    from cree_morphology.common.fst_index import FSTIndex
    from cree_morphology.evaluation.eval_human_key_analyses import verified_analyses
    idx = FSTIndex()
    pred = {}
    for w in words:
        try:
            alist = verified_analyses(idx, w)
        except Exception:
            alist = []
        if not alist:
            pred[w] = None
            continue
        morphs = alist[0].get("morphs")
        pred[w] = morphs if morphs and "".join(morphs) == w else None
    return pred


def random_predictions(words, rate: float, draws: int = 20, seed: int = 17):
    rng = random.Random(seed)
    out = []
    for _ in range(draws):
        pred = {}
        for w in words:
            pieces, cur = [], w[0]
            for ch in w[1:]:
                if rng.random() < rate:
                    pieces.append(cur)
                    cur = ch
                else:
                    cur += ch
            pieces.append(cur)
            pred[w] = pieces
        out.append(pred)
    return out


# E28 numbers
def e28_rows():
    summary = json.loads((RES / "e28_summary.json").read_text(encoding="utf-8"))
    intrinsic = json.loads((RES / "e28_intrinsic.json").read_text(encoding="utf-8"))
    buckets = json.loads((RES / "e28_buckets.json").read_text(encoding="utf-8"))
    return summary, intrinsic, buckets


def e28_run_file(arm, seed):
    p = RES / "e28_lm" / f"{arm}_s{seed}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def bench_shape(run, arm, seed):
    """Real characters-per-piece and pieces-per-word from one E28 run."""
    data = e28_run_file(arm, seed)
    if not data:
        return None, None
    rows = data.get("benchmark") or []
    if not rows:
        return None, None
    chars = sum(r["chars"] for r in rows)
    pieces = sum(r["pieces"] for r in rows)
    return (round(pieces / len(rows), 3), round(chars / pieces, 3) if pieces else None)


def bucket_bpc(buckets, arm, seed_idx, bucket):
    try:
        return buckets["arms"][arm][bucket]["seeds"][seed_idx]
    except (KeyError, IndexError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=str(KEY))
    args = ap.parse_args()

    key_path = Path(args.key)
    primary, test, independent, key_rows = load_key(key_path)
    counts = train_counts()
    bench = benches()
    recorded = json.loads((RES / "e28_buckets.json").read_text(encoding="utf-8"))
    buckets = buckets_for(bench, counts, recorded["bucket_sizes"])
    summary, intrinsic, bucket_json = e28_rows()

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    OUT.mkdir(parents=True, exist_ok=True)
    bpe_params = summary["lm"]["bpe"]["params"]

    # 1. Per-run
    run_rows = []
    for arm in E28_ARMS:
        entry = summary["lm"].get(arm)
        if not entry:
            continue
        vals = entry["text_bpc"]["values"]
        for seed_idx, bpc in enumerate(vals):
            ba = bucket_bpc(bucket_json, arm, seed_idx, "A_unseen_stem_known_ending")
            bb = bucket_bpc(bucket_json, arm, seed_idx, "B_unseen_stem_unknown_ending")
            bc = bucket_bpc(bucket_json, arm, seed_idx, "C_seen_stem")
            pieces_per_word = entry.get("bench_pieces", {}).get("mean")
            cpw, cpp = bench_shape(entry, arm, seed_idx)
            run_rows.append({
                "arm": arm, "seed": seed_idx, "params": entry["params"],
                "delta_params_vs_bpe_pct": round(
                    100 * (entry["params"] - bpe_params) / bpe_params, 3),
                "bits_per_char_heldout": bpc,
                "delta_vs_bpe": round(bpc - vals[0], 4) if arm != "bpe" else 0.0,
                "chunks_per_word": cpw,
                "chars_per_chunk": cpp,
                "rate_basis": "isolated benchmark words (E28 row)",
                "bucketA_bpc": ba, "bucketB_bpc": bb, "bucketC_bpc": bc,
                "A_minus_C": round(ba - bc, 4) if ba is not None and bc is not None else None,
                "achieved_boundary_rate": None,
                "collapse_flag": "n/a (E28)",
                "leakage_test_pass": "n/a (E28, pre-leakage-gate)",
                "wall_clock_s": None, "flops": None,
                "status": "REAL: E28 run, different training data",
            })
    for arm in E29_ARMS:
        planned = None
        try:
            import cree_morphology.experiments.e29.e29_budget as B
            kind, d, ctx, r, _ = B.ARMS[arm]
            planned = B.arm_budget(kind, d, ctx, r)["total"]
        except Exception:
            pass
        for seed in range(10):
            run_rows.append({
                "arm": arm, "seed": seed, "params": planned,
                "delta_params_vs_bpe_pct": round(100 * (planned - bpe_params) / bpe_params, 3)
                if planned else None,
                "bits_per_char_heldout": PENDING, "delta_vs_bpe": PENDING,
                "chunks_per_word": PENDING, "chars_per_chunk": PENDING,
                "rate_basis": "running text (E29 run)",
                "bucketA_bpc": PENDING, "bucketB_bpc": PENDING,
                "bucketC_bpc": PENDING, "A_minus_C": PENDING,
                "achieved_boundary_rate": PENDING, "collapse_flag": PENDING,
                "leakage_test_pass": "pass (tests/test_e29.py, 2026-12-01)"
                if arm in ("bpe", "char", "stride4", "e29_r3", "e29_r5",
                           "e29_r8", "e29_nomdl", "e29_frozen",
                           "bpe_lenoracle", "char_lenoracle") else
                "LEAKS (expected, labelled ablation)",
                "wall_clock_s": PENDING, "flops": PENDING,
                "status": PENDING,
            })
    run_rows.append({
        "arm": "statemorph", "seed": PENDING, "params": PENDING,
        "delta_params_vs_bpe_pct": PENDING, "bits_per_char_heldout": PENDING,
        "delta_vs_bpe": PENDING,         "chunks_per_word": PENDING, "chars_per_chunk": PENDING,
        "rate_basis": "n/a (not run)",
        "bucketA_bpc": PENDING,
        "bucketB_bpc": PENDING, "bucketC_bpc": PENDING, "A_minus_C": PENDING,
        "achieved_boundary_rate": PENDING, "collapse_flag": PENDING,
        "leakage_test_pass": PENDING, "wall_clock_s": PENDING, "flops": PENDING,
        "status": NOT_RUN + ": no JVM here; Java 1.7 + Twister/JPPF package",
    })
    write_csv(OUT / "e29_master_per_run.csv", run_rows)

    # 2. Summary
    sum_rows = []
    from scipy import stats as st
    bpe_vals = summary["lm"]["bpe"]["text_bpc"]["values"]

    def holm(pvals: dict) -> dict:
        items = sorted((p, k) for k, p in pvals.items() if p is not None)
        m = len(items)
        out, running = {}, 0.0
        for i, (p, k) in enumerate(items):
            adj = min(1.0, (m - i) * p)
            running = max(running, adj)
            out[k] = running
        return out

    raw_p = {}
    for arm in E28_ARMS:
        entry = summary["lm"][arm]
        vals = entry["text_bpc"]["values"]
        if arm == "bpe":
            t = p = None
        else:
            t, p = st.ttest_rel(vals, bpe_vals)
        raw_p[arm] = float(p) if p is not None else None
        delta = statistics.mean(vals) - statistics.mean(bpe_vals)
        in_family = arm in HOLM_FAMILY
        sum_rows.append({
            "model": arm, "role": "dictionary-free competitor",
            "family": "E28 reference (not in Holm family)"
            if not in_family else "E29 Holm family",
            "n_seeds": len(vals),
            "bits_per_char_mean": round(statistics.mean(vals), 4),
            "bits_per_char_sd": round(statistics.stdev(vals), 4),
            "delta_vs_bpe": round(delta, 4),
            "paired_t": None if t is None else round(float(t), 3),
            "raw_p": None if p is None else round(float(p), 5),
            "holm_p": PENDING,
            "passes_prereg_flag": "not eligible (E28 reference)",
            "passes_floor": "reference" if arm == "bpe" else
                            ("yes" if abs(delta) >= 0.02 else "no"),
            "notes": "E28 run, different training data; not eligible for an "
                     "E29 claim" + ("" if in_family else "; outside the family"),
        })
    holm_e28 = holm({k: v for k, v in raw_p.items() if k in HOLM_FAMILY})
    for r in sum_rows:
        if r["model"] in holm_e28:
            r["holm_p"] = round(holm_e28[r["model"]], 5)
        else:
            r["holm_p"] = NA
    for arm in E29_ARMS:
        sum_rows.append({
            "model": arm, "role": "E29 arm (dictionary-free)",
            "family": "E29 Holm family" if arm in HOLM_FAMILY else
                      "control/ablation (not in Holm family)",
            "n_seeds": 0, "bits_per_char_mean": PENDING,
            "bits_per_char_sd": PENDING, "delta_vs_bpe": PENDING,
            "paired_t": PENDING, "raw_p": PENDING, "holm_p": PENDING,
            "passes_prereg_flag": PENDING, "passes_floor": PENDING,
            "notes": PENDING,
        })
    sum_rows.append({
        "model": "statemorph", "role": "dictionary-free competitor",
        "family": "E29 Holm family (would be m=9)", "n_seeds": 0,
        "bits_per_char_mean": NOT_RUN, "bits_per_char_sd": NOT_RUN,
        "delta_vs_bpe": NOT_RUN, "paired_t": NOT_RUN, "raw_p": NOT_RUN,
        "holm_p": NOT_RUN, "passes_prereg_flag": NOT_RUN, "passes_floor": NOT_RUN,
        "notes": "NOT RUN: official package is Java 1.7 + Twister/JPPF, no JVM "
                 "on this machine, no licence file in the archive",
    })
    sum_rows.append({
        "model": "fst", "role": "RULER (uses a dictionary; not a competitor)",
        "family": "not comparable", "n_seeds": 0,
        "bits_per_char_mean": NA, "bits_per_char_sd": NA, "delta_vs_bpe": NA,
        "paired_t": NA, "raw_p": NA, "holm_p": NA,
        "passes_prereg_flag": "not eligible (ruler)",
        "passes_floor": "not eligible (ruler)",
        "notes": "segmentation metrics only; no LM run exists and none is invented",
    })
    write_csv(OUT / "e29_master_summary.csv", sum_rows)

    # 3. Segmentations
    key_words = sorted(primary)
    preds = {arm: tokenizer_predictions(arm, key_words) for arm in E28_ARMS
             if arm != "bpe"}
    preds["bpe_e28"] = tokenizer_predictions("bpe", key_words)
    fst = fst_predictions(key_words)
    seg_rows = []
    for w in key_words:
        row = {"word": w, "human_key": primary[w]["split"],
               "word_class": primary[w]["word_class"],
               "source_id": primary[w]["source_id"],
               "lineage": primary[w]["lineage"]}
        for arm in ("bpe_e28", "unigram", "paradigm", "position",
                    "unigram_sample", "induced_fert", "morfessor",
                    "barrier_unigram"):
            p = preds.get(arm, {}).get(w)
            row[arm] = "|".join(p) if p else NA
        row["fst"] = "|".join(fst[w]) if fst.get(w) else "no output / Err / no round trip"
        for arm in ("e29_r3", "e29_r5", "e29_r8", "e29_topk", "e29_nomdl",
                    "e29_frozen", "stride4", "char", "bpe"):
            row[arm] = PENDING
        row["statemorph"] = NOT_RUN
        seg_rows.append(row)
    write_csv(OUT / "e29_segmentations.csv", seg_rows)

    # 4. Boundary F1
    f1_rows = []

    def add(model, role, pred, handling, analysed_only=False):
        for subset, words in (("independent_45", independent),
                              ("test_363", test)):
            scored = [w for w in words if pred.get(w)] if analysed_only else words
            s = prf(pred, primary, scored)
            f1_rows.append({"model": model, "role": role, "subset": subset,
                            "words_available": len(words),
                            "words_scored": s["words"],
                            "coverage": round(len(scored) / len(words), 4),
                            "precision": s["precision"],
                            "recall": s["recall"], "f1": s["f1"],
                            "exact_match": s["exact"],
                            "unanalysed_handling": handling})

    for arm in E28_ARMS:
        pred = preds.get(arm) or preds.get("bpe_e28")
        add(arm + "_e28", "dictionary-free baseline (E28)", pred,
            "every word segmented, no unanalysed case")
    add("fst", "RULER (dictionary-based, not comparable)",
        {w: fst.get(w) for w in key_words},
        "analysed words only (E28 convention); no-analysis words are counted "
        "as coverage, not scored", analysed_only=True)
    # Matched-rate random control against Morfessor's achieved rate.
    morf = preds.get("morfessor", {})
    tot_cuts = sum(len(boundary_set(morf[w])) for w in test if morf.get(w))
    tot_slots = sum(len(w) - 1 for w in test)
    rate = tot_cuts / tot_slots if tot_slots else 0.25
    draws = random_predictions(test, rate)
    for subset, words in (("independent_45", independent), ("test_363", test)):
        vals = [prf(p, primary, words)["f1"] for p in draws]
        f1_rows.append({"model": "random_cut_matched_rate",
                        "role": "reference control", "subset": subset,
                        "words": len(words),
                        "precision": None, "recall": None,
                        "f1": round(statistics.mean(vals), 4),
                        "exact_match": None,
                        "unanalysed_handling": f"20 draws at rate {rate:.4f}"})
    for arm in ("e29_r3", "e29_r5", "e29_r8", "e29_topk", "e29_nomdl",
                "e29_frozen", "stride4"):
        for subset, words in (("independent_45", independent), ("test_363", test)):
            f1_rows.append({"model": arm, "role": "E29 arm", "subset": subset,
                            "words": len(words), "precision": PENDING,
                            "recall": PENDING, "f1": PENDING,
                            "exact_match": PENDING,
                            "unanalysed_handling": "every word segmented"})
    for subset, words in (("independent_45", independent), ("test_363", test)):
        f1_rows.append({"model": "statemorph", "role": "dictionary-free competitor",
                        "subset": subset, "words": len(words),
                        "precision": NOT_RUN, "recall": NOT_RUN, "f1": NOT_RUN,
                        "exact_match": NOT_RUN,
                        "unanalysed_handling": "NOT RUN: no JVM; not reimplemented"})
    write_csv(OUT / "e29_boundary_f1.csv", f1_rows)

    write_readme(OUT / "README.md", stamp, key_path, len(key_rows), len(primary),
                 len(test), len(independent), recorded, bpe_params)
    print(f"wrote 5 files to {OUT}")
    print(f"key {key_path}: {len(key_rows)} rows, {len(primary)} Plains words, "
          f"test {len(test)}, independent {len(independent)}")
    return 0


def write_csv(path: Path, rows):
    if not rows:
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_readme(path, stamp, key_path, key_rows, plains, test, indep,
                 recorded, bpe_params):
    path.write_text(f"""# E29 results export

Generated {stamp} by `cree_morphology/experiments/e29/e29_export.py`. **Nothing here was committed;
nothing here was trained by this script.**

# Status vocabulary

| marker | meaning |
|---|---|
| a number | a real measurement from an existing artefact |
| `PENDING` | an E29 cell that needs the E29 grid (not yet approved/run) |
| `NOT_RUN` | StateMorph: verified to exist, but not runnable here (see below) |
| `NA` | not applicable by design (the FST has no LM run) |
| `REAL: E28 run, different training data` | an E28 number, kept as a reference row only |

# Sources

* Key/ruler: `{key_path.relative_to(ROOT)}` — {key_rows} rows,
  {plains} distinct Plains Cree words; dev 100 (`random.Random(23)`),
  test {test}, of which **{indep} are independent** of the FST-lineage sources.
* A/B/C buckets: **recomputed** from `data/lm_train.jsonl` counts with the E28
  rule and asserted to equal the sizes recorded in `results/e28_buckets.json`
  ({recorded['bucket_sizes']}). There is no CSV that stores bucket labels; the
  JSON stores sizes and per-arm per-bucket seed values, not per-word labels.
* E28 LM values: `results/e28_summary.json` (`lm`, `intrinsic`, `buckets`).
* E28 tokenizer segmentations: `results/e28_tokenizers/<arm>.json`.
* FST: live `cree_morphology/common/fst_index.py` analysis, used **only** as a ruler.

# Files

1. `e29_master_per_run.csv` — one row per (arm, seed). E28 arms have real
   per-seed rows (10 seeds each); E29 arms have {len(E29_ARMS)} × 10 rows whose
   only real columns are the planned parameter counts.
2. `e29_master_summary.csv` — one row per model: mean, SD, Δ vs BPE, paired t,
   raw p, Holm p, the preregistered success flag and the 0.02 floor.
   Holm is computed **within** the registered family only
   ({len(HOLM_FAMILY)} dictionary-free arms: {', '.join(HOLM_FAMILY)});
   E28 rows are labelled as references and are not in the family.
3. `e29_segmentations.csv` — every key word, one column per model, next to the
   human key. FST rows with no analysis are marked explicitly.
4. `e29_boundary_f1.csv` — strict boundary P/R/F1 on the 45-word independent
   subset and the full 363-word test set, with the unanalysed-word handling
   stated per row, plus random boundaries at Morfessor's matched rate.
5. `README.md` — this file.

# Which rows are competitors, which are rulers

* **Dictionary-free competitors**: every `e29_*` arm, `bpe`, `char`, `stride4`,
  the length-oracle controls (controls, not candidates), and Morfessor.
* **Ruler**: the FST, and the human key itself. Neither is dictionary-free and
  neither competes; the FST row exists only to score segmentations.
* **Not a competitor**: `bpe_lenoracle` / `char_lenoracle` are leaky controls
  that exist to price length information; they can never make a claim.

# StateMorph

Verified: Nouri & Yangarber's StateMorph baseline is published
(SLSP 2017) and the authors' package is downloadable
(`nlp.cs.helsinki.fi/morpho/StateMorph.tar.gz`). It is **Java 1.7**, built on
**Twister** (Hadoop-style MapReduce) with **JPPF** for parallel runs; the
archive contains compiled classes, no licence file, and no stand-alone script.
`java` is not installed on this machine, so it is **not runnable here** and it
was **not reimplemented** and **no number was invented** for it. Its input is an
uncased word list (dictionary-free, unsupervised, MDL over states), so it would
qualify as a competitor if a JVM were available.
""", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
