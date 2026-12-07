"""E28: aggregate intrinsic and LM results, apply the pre-registered rule.

    python cree_morphology/experiments/e28/e28_report.py

Writes `results/e28_summary.json` and prints Markdown tables.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
ARMS = ["bpe", "unigram", "induced_fert", "barrier_unigram", "morfessor",
        "position", "unigram_sample", "paradigm"]
SEEDS = list(range(10))


def load_runs(arm, seeds=SEEDS):
    out = []
    for s in seeds:
        p = RES / "e28_lm" / f"{arm}_s{s}.json"
        if p.exists():
            out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def paired(a, b):
    d = np.array(a) - np.array(b)
    if len(d) < 2 or np.allclose(d, 0):
        return {"n": len(d), "mean": 0.0, "t": None, "p": None, "sd": 0.0}
    t, p = stats.ttest_rel(a, b)
    return {"n": len(d), "mean": round(float(d.mean()), 4),
            "sd": round(float(d.std(ddof=1)), 4),
            "t": round(float(t), 3), "p": round(float(p), 5)}


def main() -> int:
    intrinsic = json.loads((RES / "e28_intrinsic.json").read_text(encoding="utf-8"))
    buckets = json.loads((RES / "e28_buckets.json").read_text(encoding="utf-8")) \
        if (RES / "e28_buckets.json").exists() else None

    lm = {}
    for arm in ARMS:
        runs = load_runs(arm)
        if not runs:
            lm[arm] = {"status": "missing"}
            continue
        fields = {"text_bpc": lambda r: r["text"]["bpc_all"],
                  "unseen_bpc": lambda r: r["text"]["bpc_unseen"],
                  "bench_bpc": lambda r: r["benchmark_summary"]["bpc"],
                  "bench_pieces": lambda r: r["benchmark_summary"]["pieces_per_word"],
                  "acc": lambda r: r["text"]["next_token_acc"],
                  "acc_unseen": lambda r: r["text"]["next_token_acc_unseen"]}
        entry = {"seeds": [r["seed"] for r in runs],
                 "params": runs[0]["params"], "vocab": runs[0]["vocab"],
                 "pieces": runs[0]["pieces"]}
        for name, fn in fields.items():
            vals = [fn(r) for r in runs if fn(r) is not None]
            entry[name] = {"mean": round(statistics.fmean(vals), 4),
                           "sd": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
                           "values": [round(v, 4) for v in vals]}
        lm[arm] = entry

    ref = lm.get("bpe", {})
    for arm in ARMS:
        if arm == "bpe" or "status" in lm[arm]:
            continue
        getters = {"text_bpc": lambda r: r["text"]["bpc_all"],
                   "unseen_bpc": lambda r: r["text"]["bpc_unseen"],
                   "bench_bpc": lambda r: r["benchmark_summary"]["bpc"]}
        for name, fn in getters.items():
            a = [fn(r) for r in load_runs(arm)]
            b = [fn(r) for r in load_runs("bpe")]
            lm[arm][f"{name}_vs_bpe"] = paired(a, b)

    # Pre-registered success rule
    winners = []
    for arm in ARMS:
        if arm == "bpe" or "status" in lm[arm]:
            continue
        t_all = lm[arm]["text_bpc_vs_bpe"]
        t_un = lm[arm]["unseen_bpc_vs_bpe"]
        deg_all = t_all["mean"]
        deg_un = t_un["mean"]
        ok_literal = (t_all["t"] is not None and abs(t_all["t"]) >= 4
                      and deg_all <= 0.05 and deg_un <= 0.10)
        # The registered rule bounded degradation but did not require a gain.
        # A directional win additionally requires delta < 0 (lower BPC).
        ok_direction = ok_literal and deg_all < 0
        lm[arm]["success_rule"] = {
            "t_all": t_all["t"], "delta_all": deg_all,
            "delta_unseen": deg_un, "passes": bool(ok_literal),
            "passes_direction": bool(ok_direction)}

    summary = {"intrinsic": intrinsic["arms"], "tuning": intrinsic.get("tuning"),
               "lm": lm, "buckets": buckets}
    (RES / "e28_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("## Intrinsic\n")
    print("| arm | test F1 | n | CI | exact | indep F1 | indep n | fert | active |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        a = intrinsic["arms"][arm]
        t = a["test"]
        print(f"| {arm} | {t['f1']:.3f} | {t['words']} | "
              f"{t['f1_ci95'][0]:.3f}-{t['f1_ci95'][1]:.3f} | "
              f"{t['exact_match']:.3f} | {a['test_independent']['f1']:.3f} | "
              f"{a['test_independent']['words']} | {a['fertility_test']:.2f} | "
              f"{a['active_share']:.2f} |")
    print("\n## LM\n")
    print("| arm | text BPC | unseen BPC | bench BPC | Δtext | t | Δunseen | t | pieces |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        e = lm[arm]
        if "status" in e:
            print(f"| {arm} | missing | | | | | | | |")
            continue
        print(f"| {arm} | {e['text_bpc']['mean']:.4f} | {e['unseen_bpc']['mean']:.4f} | "
              f"{e['bench_bpc']['mean']:.4f} | "
              f"{e.get('text_bpc_vs_bpe', {}).get('mean', 0):.4f} | "
              f"{e.get('text_bpc_vs_bpe', {}).get('t')} | "
              f"{e.get('unseen_bpc_vs_bpe', {}).get('mean', 0):.4f} | "
              f"{e.get('unseen_bpc_vs_bpe', {}).get('t')} | "
              f"{e['bench_pieces']['mean']:.2f} |")
    print(f"\nwrote {RES / 'e28_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
