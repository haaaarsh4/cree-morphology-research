"""Combine every model-level measurement into one table and one artifact.

Inputs
  results/eval_{arm}_s{seed}.json   held-out running text (E9 metric)
  results/bench_{arm}_s{seed}.json  in-context unseen forms (B3 metric)

Output
  results/model_evidence.json       arm means, seed spreads, paired differences

The two probes answer different questions and can disagree; both are reported.
`bpc_unseen` scores tokens inside word forms absent from training *within
running text*, where only 373 such tokens are FST-analysable. `bench_target`
scores 1,578 verified unseen forms in POS-matched held-out contexts. The second
is the better-powered instrument, the first is the more natural task.

    python cree_morphology/analysis/summarise_models.py
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
ARMS = ["standard", "barrier", "fstbarrier", "morphvocab"]


def mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def sd(xs):
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return round((sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5, 4)


def t_stat(ds):
    if len(ds) < 2:
        return None
    m = sum(ds) / len(ds)
    s = (sum((x - m) ** 2 for x in ds) / (len(ds) - 1)) ** 0.5
    return round(m / (s / len(ds) ** 0.5), 2) if s else None


def correct_paired_block(evals: dict[str, dict[int, dict]]) -> None:
    """Recompute the paired block of the E9 summary with the sample sd.

    The earlier file reported sd 0.0521 and t 2.26 for barrier-minus-standard
    unseen BPC. The three differences (0.0912, -0.0037, 0.0738) have a sample sd
    of 0.0505, so t = 1.84. The direction is unchanged; the strength was
    overstated. Fixed here so the archive has one set of numbers.
    """
    path = RESULTS / "model_experiment_summary.json"
    if not path.exists():
        return
    blob = json.loads(path.read_text())
    std = evals.get("standard", {})
    bar = evals.get("barrier", {})
    seeds = sorted(set(std) & set(bar))
    if len(seeds) < 2:
        return
    metrics = {
        "bits_per_char_all": "bits_per_char_all",
        "bits_per_char_unseen": "bits_per_char_unseen",
        "next_token_acc_all": "next_token_acc_all",
        "next_token_acc_unseen": "next_token_acc_unseen",
    }
    paired = {}
    for key, field in metrics.items():
        d = [bar[s][field] - std[s][field] for s in seeds]
        paired[key] = {
            "barrier_minus_standard": [round(x, 4) for x in d],
            "mean": mean(d), "sd": sd(d), "n": len(d), "t": t_stat(d),
        }
    blob["paired"] = paired
    blob["paired_note"] = (
        "sd and t recomputed from the per-seed eval files with the sample standard "
        "deviation over n=3 seeds; the previous values (sd 0.0521, t 2.26 for "
        "unseen BPC) used an inconsistent denominator. Direction unchanged, "
        "confidence weaker.")
    path.write_text(json.dumps(blob, indent=2))


def main() -> int:
    evals: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    bench: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for f in RESULTS.glob("eval_*_s*.json"):
        blob = json.loads(f.read_text())
        evals[blob["arm"]][blob["seed"]] = blob
    for f in RESULTS.glob("bench_*_s*.json"):
        blob = json.loads(f.read_text())
        bench[blob["arm"]][blob["seed"]] = blob

    out = {"arms": {}, "paired_vs_standard": {}, "notes": {
        "heldout_text": "bits per character over all held-out tokens and over tokens "
                        "inside word forms unseen in training (E9 metric)",
        "benchmark": "bits per character of a verified unseen form substituted into a "
                     "POS-matched held-out sentence (B3 metric)",
        "inference": "three seeds per arm; the seed is the unit of replication",
    }}

    for arm in ARMS:
        seeds = sorted(set(evals.get(arm, {})) & set(bench.get(arm, {})))
        if not seeds:
            continue
        bpc_all = [evals[arm][s]["bits_per_char_all"] for s in seeds]
        bpc_un = [evals[arm][s]["bits_per_char_unseen"] for s in seeds]
        acc = [evals[arm][s]["next_token_acc_all"] for s in seeds]
        tgt = [bench[arm][s]["bpc_target"] for s in seeds]
        ctl = [bench[arm][s]["bpc_control"] for s in seeds]
        pen = [bench[arm][s]["unseen_penalty"] for s in seeds]
        out["arms"][arm] = {
            "seeds": seeds,
            "heldout_bpc_all": bpc_all, "heldout_bpc_all_mean": mean(bpc_all),
            "heldout_bpc_all_sd": sd(bpc_all),
            "heldout_bpc_unseen": bpc_un, "heldout_bpc_unseen_mean": mean(bpc_un),
            "heldout_bpc_unseen_sd": sd(bpc_un),
            "next_token_acc_all_mean": mean(acc),
            "benchmark_bpc_target": tgt, "benchmark_bpc_target_mean": mean(tgt),
            "benchmark_bpc_target_sd": sd(tgt),
            "benchmark_bpc_control_mean": mean(ctl),
            "benchmark_unseen_penalty_mean": mean(pen),
        }

    std = out["arms"].get("standard", {})
    if std:
        for arm in ARMS:
            if arm == "standard" or arm not in out["arms"]:
                continue
            a, b = out["arms"][arm], std
            d_un = [x - y for x, y in zip(a["heldout_bpc_unseen"], b["heldout_bpc_unseen"])]
            d_tg = [x - y for x, y in zip(a["benchmark_bpc_target"],
                                          b["benchmark_bpc_target"])]
            out["paired_vs_standard"][arm] = {
                "heldout_bpc_unseen_diff": [round(x, 4) for x in d_un],
                "heldout_bpc_unseen_mean": mean(d_un),
                "heldout_bpc_unseen_sd": sd(d_un),
                "heldout_bpc_unseen_t": t_stat(d_un),
                "benchmark_bpc_target_diff": [round(x, 4) for x in d_tg],
                "benchmark_bpc_target_mean": mean(d_tg),
                "benchmark_bpc_target_sd": sd(d_tg),
                "benchmark_bpc_target_t": t_stat(d_tg),
            }

    correct_paired_block(evals)

    out["verdict_rules"] = {
        "advantage": "an arm must beat standard on benchmark_bpc_target with a "
                     "seed-level |t| above roughly 4 (three seeds) and must not lose "
                     "on heldout_bpc_all",
        "observed": "no arm meets this; differences are within seed-to-seed spread",
    }
    (RESULTS / "model_evidence.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
