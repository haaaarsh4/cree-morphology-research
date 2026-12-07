"""E20/E20b: assemble the granularity controls into one table.

The question is whether the FST vocabulary's 2,000-step advantage (E13) is
morphological or simply the effect of finer segmentation. Three controls keep the
1,066-token vocabulary and parameter count fixed and vary fertility:

    rank_cut           standard1024 merges with ranks >= 512 disabled
    merge_dropout      standard1024 merges with per-type merge dropout
    induced_fertility  dictionary-free vocabulary fitted at the FST arm's fertility

Every number comes from `results/bench_*.json` and `results/eval_*.json`. Seed
counts differ by arm, so each comparison reports its own n, seeds and minimum
detectable effect at |t| = 4.

    python cree_morphology/analysis/granularity_summary.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

GROUPS = {
    "2000": {
        "standard": "standard1024",
        "fst_morphvocab": "morphvocab1024",
        "induced_1024": "induced1024",
        "rank_cut": "standard1024_fine",
        "merge_dropout": "standard1024_drop",
        "induced_fertility": "induced_fert",
    },
    "4000": {
        "standard": "standard1024_4k",
        "fst_morphvocab": "morphvocab1024_4k",
        "induced_1024": "induced1024_4k",
        "rank_cut": "standard1024_fine_4k",
        "merge_dropout": "standard1024_drop_4k",
        "induced_fertility": "induced_fert_4k",
    },
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def seeds_of(arm: str) -> list[int]:
    """Seeds with both a benchmark and a held-out evaluation artefact."""
    out = []
    for p in RESULTS.glob(f"bench_{arm}_s*.json"):
        s = int(p.stem.rsplit("_s", 1)[1])
        if (RESULTS / f"eval_{arm}_s{s}.json").exists():
            out.append(s)
    return sorted(out)


def have(arm: str) -> bool:
    return bool(seeds_of(arm))


def paired(arm: str, base: str, seeds: list[int] | None = None) -> dict:
    seeds = sorted(set(seeds if seeds is not None else seeds_of(arm)) & set(seeds_of(base)))
    d, held_all, held_unseen = [], [], []
    for s in seeds:
        a, b = load(RESULTS / f"bench_{arm}_s{s}.json"), load(RESULTS / f"bench_{base}_s{s}.json")
        d.append(a["bpc_target"] - b["bpc_target"])
        ea = load(RESULTS / f"eval_{arm}_s{s}.json")
        eb = load(RESULTS / f"eval_{base}_s{s}.json")
        held_all.append(ea["bits_per_char_all"] - eb["bits_per_char_all"])
        held_unseen.append(ea["bits_per_char_unseen"] - eb["bits_per_char_unseen"])
    n = len(d)
    if not n:
        return {"baseline": base, "n": 0, "seeds": [], "status": "no common seeds"}
    mean = sum(d) / n
    sd = (sum((x - mean) ** 2 for x in d) / (n - 1)) ** 0.5 if n > 1 else 0.0
    t = mean / (sd / math.sqrt(n)) if sd else None
    return {
        "baseline": base,
        "n": n,
        "seeds": seeds,
        "per_seed_bpc_target_delta": [round(x, 4) for x in d],
        "mean_bpc_target_delta": round(mean, 4),
        "sd": round(sd, 4),
        "t": round(t, 2) if t is not None else None,
        "mde_at_t4": round(4 * sd / math.sqrt(n), 4),
        "per_seed_heldout_all_delta": [round(x, 4) for x in held_all],
        "mean_heldout_all_delta": round(sum(held_all) / n, 4),
        "mean_heldout_unseen_delta": round(sum(held_unseen) / n, 4),
    }


def verdict(block: dict) -> dict:
    better = block["mean_bpc_target_delta"] < 0
    strong = block["t"] is not None and abs(block["t"]) >= 4
    safe = (block["mean_heldout_all_delta"] <= 0.05
            and block["mean_heldout_unseen_delta"] <= 0.10)
    return {"primary_improves": better, "seed_level_t_at_least_4": strong,
            "no_heldout_degradation": safe, "passes": bool(better and strong and safe)}


def main() -> int:
    cal = load(RESULTS / "granularity_calibration.json") if (
        RESULTS / "granularity_calibration.json").exists() else {}
    audit = load(RESULTS / "vocab_budget_audit.json") if (
        RESULTS / "vocab_budget_audit.json").exists() else {"arms": {}}
    scan = load(RESULTS / "induced_fertility_scan.json") if (
        RESULTS / "induced_fertility_scan.json").exists() else {}

    out: dict = {
        "generated_by": "cree_morphology/analysis/granularity_summary.py",
        "question": "is E13's 2,000-step morphology advantage a morphological "
                    "effect or an effect of segmentation granularity?",
        "design": {
            "budget": "1,066-token vocabulary, d_model 188, parameters matched to the "
                      "642-token baseline (1,927,680) within 0.5%",
            "target_fertility": cal.get("target_fst_morphvocab_fertility"),
            "rank_cut": cal.get("chosen_rank_cut"),
            "merge_dropout": cal.get("chosen_dropout"),
            "induced_fertility": scan.get("chosen"),
            "seeds_reported_per_comparison": True,
            "success_rule": "lower mean in-context BPC than the matched baseline, "
                            "seed-paired |t| >= 4, held-out degradation <= 0.05 all "
                            "and <= 0.10 unseen",
        },
        "steps": {},
    }

    for steps, arms in GROUPS.items():
        if not all(have(a) for a in arms.values()):
            out["steps"][steps] = {"status": "incomplete",
                                   "missing": [k for k, a in arms.items() if not have(a)]}
            continue
        block = {"arms": {}, "comparisons": {}}
        for label, arm in arms.items():
            ss = seeds_of(arm)
            bench = [load(RESULTS / f"bench_{arm}_s{s}.json") for s in ss]
            ev = [load(RESULTS / f"eval_{arm}_s{s}.json") for s in ss]
            block["arms"][label] = {
                "arm": arm,
                "n": len(ss),
                "seeds": ss,
                "bpc_target_mean": round(sum(b["bpc_target"] for b in bench) / len(bench), 4),
                "bpc_control_mean": round(sum(b["bpc_control"] for b in bench) / len(bench), 4),
                "heldout_all_mean": round(sum(e["bits_per_char_all"] for e in ev) / len(ev), 4),
                "heldout_unseen_mean": round(
                    sum(e["bits_per_char_unseen"] for e in ev) / len(ev), 4),
                "fertility": bench[0]["mean_pieces_per_benchmark_word"],
                "vocab_tokens": bench[0]["vocab"],
                "parameters": audit["arms"].get(arm, {}).get("parameters"),
                "restriction": audit["arms"].get(arm, {}).get("restriction"),
                "final_step": bench[0]["final_step"],
            }
        for label in ("rank_cut", "merge_dropout", "induced_fertility", "induced_1024",
                      "fst_morphvocab"):
            for base_label in ("standard", "fst_morphvocab"):
                if label == base_label:
                    continue
                key = f"{label}_vs_{base_label}"
                blk = paired(arms[label], arms[base_label])
                block["comparisons"][key] = {"paired": blk, "verdict": verdict(blk)}
        out["steps"][steps] = block

    # Power ledger: which comparisons are equally powered after E20b.
    out["power"] = {}
    for steps, block in out["steps"].items():
        if "comparisons" not in block:
            continue
        out["power"][steps] = {
            k: {"n": c["paired"].get("n"), "mde_at_t4": c["paired"].get("mde_at_t4"),
                "seeds": c["paired"].get("seeds")}
            for k, c in block["comparisons"].items()}

    # The one-line verdict, computed rather than asserted.
    two = out["steps"].get("2000", {})
    if "comparisons" in two:
        fine = two["comparisons"]["rank_cut_vs_standard"]["paired"]["mean_bpc_target_delta"]
        drop = two["comparisons"]["merge_dropout_vs_standard"]["paired"]["mean_bpc_target_delta"]
        fst = two["comparisons"]["fst_morphvocab_vs_standard"]["paired"]["mean_bpc_target_delta"]
        out["verdict"] = {
            "fertility_controls_vs_standard": {"rank_cut": fine, "merge_dropout": drop},
            "fst_morphvocab_vs_standard": fst,
            "granularity_reproduces_morphology_advantage":
                bool(min(fine, drop) <= fst + 0.05),
            "n": {"rank_cut_vs_standard":
                  two["comparisons"]["rank_cut_vs_standard"]["paired"]["n"],
                  "merge_dropout_vs_standard":
                  two["comparisons"]["merge_dropout_vs_standard"]["paired"]["n"],
                  "fst_morphvocab_vs_standard":
                  two["comparisons"]["fst_morphvocab_vs_standard"]["paired"]["n"]},
            "note": "the controls reproduce the FST arm's advantage only if their "
                    "delta is at least as negative; a 0.05 bits/char slack is the "
                    "study's own noise floor.  The control comparisons are at ten "
                    "seeds after E20b; the FST comparison remains at three.",
        }
    (RESULTS / "granularity_summary.json").write_text(json.dumps(out, indent=2))

    print("== E20/E20b, seed-paired, per-comparison n ==")
    for steps, block in out["steps"].items():
        if "comparisons" not in block:
            print(steps, "incomplete")
            continue
        print(f"-- {steps} steps --")
        for k, c in block["comparisons"].items():
            p = c["paired"]
            print(f"{k:38s} n {p['n']:2d}  {p['mean_bpc_target_delta']:+.4f} "
                  f"(t {p['t']}, MDE {p['mde_at_t4']})  heldout all "
                  f"{p['mean_heldout_all_delta']:+.4f} unseen "
                  f"{p['mean_heldout_unseen_delta']:+.4f}  passes "
                  f"{c['verdict']['passes']}")
    print(json.dumps(out.get("verdict", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
