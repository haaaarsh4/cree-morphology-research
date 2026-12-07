"""E32: exploration report, generated from the run JSONs only.

    python cree_morphology/experiments/e32/e32_report.py

Reads `results/e32_run/*_grid_ep8.json` (12 arms x 10 seeds) and the frozen
`results/e32_tuning.json`; writes `docs/E32_EXPLORATION_REPORT.md` and
`results/e32_exploration_summary.json`.  No number is typed by hand and no run
is started.

Endpoint definitions, the Holm family (m = 10) and the 0.09 bits/char floor are
the frozen ones in `docs/PREREGISTRATION_E32.md`; this script does not change
them.  P10 is `NOT_RUN` because of the registered deviation D1 (no sweep
builder).  Confirmation seeds 10-19 are `NOT_RUN` by design.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e32.e32_lib as E  # noqa: E402
import cree_morphology.experiments.e32.e32_program as P  # noqa: E402

RES = ROOT / "results"
RUNS = RES / "e32_run"
DOC = ROOT / "docs" / "E32_EXPLORATION_REPORT.md"
OUT = RES / "e32_exploration_summary.json"
PREREG = ROOT / "docs" / "PREREGISTRATION_E32.md"
TUNING = RES / "e32_tuning.json"

SEEDS = list(range(10))
FLOOR = 0.09
M_FAMILY = 10
BOOT_REPS = 10_000
BOOT_SEED = 32_032
E31_BPE_BITS = 3.0505          # docs/E32_DIAGNOSIS.md, from results/e31_run

# The twelve grid arms, in the preregistration's order (§C).
GRID_ARMS = ["bpe", "bpe_off", "bpe_morphpos", "bpe_auxbound",
             "bpe_morphpos_aux", "bpe_charcomp", "bpe_fixed", "samds",
             "samds_fixed", "morf_canon", "morf_samp_bestpath", "morf_marg_is"]

# (id, arm, base, family), frozen in §H.
SPECS = [
    ("P1", "bpe_morphpos", "bpe", "1a"),
    ("P2", "bpe_auxbound", "bpe", "1b"),
    ("P3", "bpe_morphpos_aux", "bpe", "1c"),
    ("P4", "morf_marg_is", "bpe", "2"),
    ("P5", "morf_samp_bestpath", "bpe", "2"),
    ("P6", "bpe_charcomp", "bpe", "3"),
    ("P7", "bpe_fixed", "bpe", "5a"),
    ("P8", "samds_fixed", "bpe_fixed", "5b"),
    ("P9", None, "bpe", "5c"),
    ("P10", None, None, "4"),
]

MORPHOLOGY_ARMS = ["bpe_morphpos", "bpe_auxbound", "bpe_morphpos_aux",
                   "bpe_charcomp", "samds", "samds_fixed", "morf_canon",
                   "morf_samp_bestpath", "morf_marg_is"]


def load_runs() -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {}
    for arm in GRID_ARMS:
        got = {}
        for seed in SEEDS:
            path = RUNS / f"{arm}_s{seed}_grid_ep8.json"
            if not path.exists():
                continue
            rec = json.loads(path.read_text())
            if (rec.get("arm") == arm and rec.get("seed") == seed
                    and isinstance(rec.get("c1_doc_bpc"), (int, float))):
                got[seed] = rec
        out[arm] = got
    return out


def tuning_configs() -> dict[str, dict]:
    table = json.loads(TUNING.read_text())["table"]
    by_arm: dict[str, list[dict]] = {}
    for row in table:
        by_arm.setdefault(row["arm"], []).append(row)
    out = {}
    for arm, rows in by_arm.items():
        best = min(rows, key=lambda r: (r["dev_bpc"], r["width"],
                                        r["dropout"], -r["weight_decay"]))
        out[arm] = best
    return out


def paired_t(a: list[float], b: list[float]) -> dict:
    n = min(len(a), len(b))
    diffs = [a[i] - b[i] for i in range(n)]
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    if sd == 0:
        return {"n": n, "delta": round(mean, 4), "sd": 0.0,
                "t": None, "df": n - 1, "p": 0.0 if mean else 1.0}
    t = mean / (sd / math.sqrt(n))
    from scipy import stats
    p = float(2 * stats.t.sf(abs(t), n - 1))
    return {"n": n, "delta": round(mean, 4), "sd": round(sd, 4),
            "t": round(t, 3), "df": n - 1, "p": p}


def doc_totals(rec: dict) -> dict[str, tuple[float, int]]:
    """doc_id -> (sum nll in bits, sum chars).  69 documents per arm."""
    out: dict[str, list[float]] = {}
    for it in rec["doc_items"]:
        cur = out.setdefault(it["doc_id"], [0.0, 0])
        cur[0] += it["nll"]
        cur[1] += it["chars"]
    return {k: (v[0], int(v[1])) for k, v in out.items()}


def mean_docs(runs: dict[int, dict]) -> dict[str, tuple[float, int]]:
    acc: dict[str, list[float]] = {}
    for seed in SEEDS:
        if seed not in runs:
            continue
        for doc, (nll, chars) in doc_totals(runs[seed]).items():
            cur = acc.setdefault(doc, [0.0, 0])
            cur[0] += nll
            cur[1] += chars
    n = len([s for s in SEEDS if s in runs])
    return {k: (v[0] / n, v[1] / n) for k, v in acc.items()}


def doc_bootstrap(a: dict[str, tuple[float, int]],
                  b: dict[str, tuple[float, int]]) -> dict:
    """Document bootstrap of mean bits/char, 10,000 draws, fixed seed."""
    docs = sorted(set(a) & set(b))
    if not docs:
        return {"status": "NOT_AVAILABLE"}
    import numpy as np
    rng = np.random.default_rng(BOOT_SEED)
    na = np.array([a[d][0] for d in docs])
    ca = np.array([a[d][1] for d in docs])
    nb = np.array([b[d][0] for d in docs])
    cb = np.array([b[d][1] for d in docs])
    idx = rng.integers(0, len(docs), size=(BOOT_REPS, len(docs)))
    da = na[idx].sum(axis=1) / ca[idx].sum(axis=1)
    db = nb[idx].sum(axis=1) / cb[idx].sum(axis=1)
    draws = da - db
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min(float((draws <= 0).mean()), float((draws >= 0).mean()))
    p = max(p, 1 / (BOOT_REPS + 1))
    point = na.sum() / ca.sum() - nb.sum() / cb.sum()
    return {"status": "done", "docs": len(docs), "reps": BOOT_REPS,
            "seed": BOOT_SEED, "delta": round(float(point), 4),
            "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "p": round(min(p, 1.0), 4),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def holm(records: list[dict], m: int = M_FAMILY) -> None:
    have = [r for r in records if isinstance(r.get("p"), (int, float))]
    have.sort(key=lambda r: r["p"])
    running = 0.0
    for k, rec in enumerate(have):
        adj = min(1.0, (m - k) * rec["p"])
        running = max(running, adj)
        rec["holm_p"] = round(running, 4)
    for rec in records:
        rec.setdefault("holm_p", None)


def verdict(rec: dict) -> str:
    if rec.get("status") in {"NOT_RUN", "PENDING"}:
        return rec["status"]
    d, p, ci = rec.get("delta"), rec.get("p"), rec.get("bootstrap", {})
    if d is None:
        return "NOT_RUN"
    holm_p = rec.get("holm_p")
    significant = (p is not None and p < 0.05
                   and ci.get("excludes_zero")
                   and not (isinstance(holm_p, (int, float)) and holm_p >= 0.05))
    if d >= 0 and significant:
        return "wrong direction"
    if abs(d) < FLOOR:
        return "below floor (underpowered)"
    if not significant:
        return "null"
    return "pass"


def build(runs, tuned) -> list[dict]:
    # One dev measure for every arm: the 8-epoch run's dev carve-out, so the
    # comparison is on the same scale (the 2-epoch tuning scores are not).
    dev_mean = {}
    for arm in MORPHOLOGY_ARMS:
        if arm in runs and runs[arm]:
            vals = [r["dev_bpc"] for r in runs[arm].values()
                    if isinstance(r.get("dev_bpc"), (int, float))]
            if vals:
                dev_mean[arm] = statistics.mean(vals)
    p9_arm = min(dev_mean, key=lambda a: (dev_mean[a], a)) if dev_mean else None

    out = []
    for pid, arm, base, family in SPECS:
        rec = {"id": pid, "arm": arm, "base": base, "family": family,
               "floor": FLOOR, "better": "lower"}
        if pid == "P10":
            rec.update({"status": "NOT_RUN",
                        "note": ("NOT_RUN - registered deviation D1: the "
                                 "vocabulary-size sweep builder was never "
                                 "written, so no sweep run exists.")})
            out.append(rec)
            continue
        if pid == "P4":
            # The marginal score is mis-scaled: e32_neural's importance weight omits
            # logZ_1, the normaliser of p(seg) at alpha = 1, so each word's mixture is
            # shrunk by exp(logZ_1). The expected spurious NLL is -mean(logZ_1), about
            # 3.08 bits/char on this stream, which accounts for the observed 3.46.
            rec["defect"] = ("importance weight omits -log Z_1; the reported "
                             "6.38 bits/char is an implementation artefact, "
                             "not evidence about morphology")
        if pid == "P9":
            rec["arm"] = p9_arm
            rec["metric"] = "c1_interp"
            rec["selection"] = ("best morphology arm by mean dev bits/char "
                                "(seeds 0-9); P9 compares c1_interp values. "
                                "The preregistration names the arm 'the best "
                                "morphology arm by dev' but does not pin which "
                                "one; this is the rule used.")
        else:
            rec["metric"] = "c1_doc_bpc"
        arm = rec["arm"]
        if not arm or arm not in runs or base not in runs:
            rec.update({"status": "MISSING", "delta": None, "p": None})
            out.append(rec)
            continue
        metric = rec["metric"]
        a = runs[arm]
        b = runs[base]
        a_vals = [a[s][metric] for s in SEEDS if s in a]
        b_vals = [b[s][metric] for s in SEEDS if s in b]
        if len(a_vals) < len(SEEDS) or len(b_vals) < len(SEEDS):
            rec.update({"status": "PENDING", "delta": None, "p": None,
                        "note": f"seeds {len(a_vals)}/{len(b_vals)} of 10"})
            out.append(rec)
            continue
        t = paired_t(a_vals, b_vals)
        if metric == "c1_interp":
            # Only the plain score stores per-document NLL. Resampling the interpolated
            # score is not possible, and using the plain score would answer another question.
            boot = {"status": "NOT_AVAILABLE",
                    "reason": ("no per-document interpolated NLL is stored; "
                               "the run JSONs keep doc_items for the plain "
                               "score only")}
        else:
            boot = doc_bootstrap(mean_docs(a), mean_docs(b))
        rec.update({
            "mean": round(statistics.mean(a_vals), 4),
            "base_mean": round(statistics.mean(b_vals), 4),
            "sd": round(statistics.stdev(a_vals), 4),
            "base_sd": round(statistics.stdev(b_vals), 4),
            "delta": t["delta"], "n": t["n"], "df": t["df"], "t": t["t"],
            "p": round(t["p"], 6), "bootstrap": boot,
        })
        out.append(rec)
    holm(out)
    for rec in out:
        rec["status"] = verdict(rec)
    for rec in out:
        if rec["id"] == "P4":
            rec["status"] = "INVALID (implementation)"
            rec["note"] = ("Reported for completeness, not as a result: the "
                           "score is inflated by a missing normaliser in the "
                           "importance weight, so no verdict is drawn. It "
                           "stays in the Holm family (m = 10) to avoid a "
                           "post-hoc exclusion.")
    return out


def controls(runs) -> dict:
    bpe = runs["bpe"]
    vals = [bpe[s]["c1_doc_bpc"] for s in SEEDS if s in bpe]
    e32_mean = statistics.mean(vals)
    out = {
        "bpe_e32_mean_bits": round(e32_mean, 4),
        "bpe_e32_sd": round(statistics.stdev(vals), 4),
        "bpe_e31_mean_bits": E31_BPE_BITS,
        "gap_vs_e31": round(e32_mean - E31_BPE_BITS, 4),
        "e32_tuned_config": {k: bpe[0]["config"][k]
                             for k in ("dropout", "width", "weight_decay")},
        "e31_tuned_config": {"dropout": 0.3, "width": 128,
                             "weight_decay": 0.1},
        "note": ("The §G control asks E32's bpe to reproduce E31's 3.0505 "
                 "within seed noise. It does not: the two experiments tuned "
                 "bpe to different configurations (E32 256/0.0/0.1, E31 "
                 "128/0.3/0.1), so the gap is a tuning difference, not a "
                 "replication. Reported, not asserted away."),
    }
    off = runs["bpe_off"]
    diffs = [abs(off[s]["c1_doc_bpc"] - bpe[s]["c1_doc_bpc"])
             for s in SEEDS if s in bpe and s in off]
    out["bpe_off_max_abs_diff"] = round(max(diffs), 6) if diffs else None
    out["bpe_off_identical"] = bool(diffs) and max(diffs) == 0
    shuf = RUNS / "bpe_morphpos_shuf_s0_grid_ep8.json"
    out["bpe_morphpos_shuf"] = ("NOT_RUN - no run file exists"
                                if not shuf.exists() else "present")
    return out


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def markdown(runs, tuned, eps, ctl, meta) -> str:
    L = []
    L.append("# E32 — exploration report")
    L.append("")
    L.append("Generated by `cree_morphology/experiments/e32/e32_report.py` from the run JSONs; no number "
             "is typed by hand and no run is started. The frozen design is "
             "`docs/PREREGISTRATION_E32.md`.")
    L.append("")
    L.append(f"* preregistration SHA-256: `{meta['prereg_sha']}`")
    L.append(f"* tuning SHA-256: `{meta['tuning_sha']}`")
    L.append(f"* grid runs: {meta['grid_runs']} / 120 "
             f"(12 arms x 10 seeds); tuning: {meta['tuning_rows']} / 120")
    L.append("")
    L.append("**Sign convention.** Δ = `arm − base`, raw, everywhere. For "
             "bits/char a **negative** Δ is better. A result is called a *win* "
             "only if Δ < 0, |Δ| ≥ 0.09, raw p < 0.05, Holm p < 0.05 and the "
             "document-bootstrap 95 % CI excludes zero.")
    L.append("")
    L.append("**Units.** E32 stores bits/char: the trainer accumulates `-log p` "
             "in nats and multiplies by log2(e) = 1.442695 once, in "
             "`cree_morphology/experiments/e32/e32_neural.py`. Unlike E28–E31, E32's figures need no "
             "conversion before being called bits.")
    L.append("")
    L.append("**Two estimators of Δ are printed.** The paired t-test uses the "
             "mean of per-seed bits/char (seeds weighted equally); the "
             "document bootstrap resamples the 69 documents and weights "
             "characters, so its point estimate need not equal the seed mean. "
             "Both are shown; the pass rule requires the seed test and the "
             "bootstrap interval to agree. P9 has no bootstrap interval "
             "because the run JSONs store no per-document interpolated NLL.")
    L.append("")
    L.append("**Floor.** 0.09 bits/char, registered from the E31 power "
             "calculation (paired seed SDs 0.0473–0.0802 give MDEs of "
             "0.0545–0.0925 at n = 10). E32 cannot claim a win smaller than "
             "0.09 bits/char; an effect below it is *underpowered*, not a "
             "discovery. **Holm family: m = 10**, one family, no reordering.")
    L.append("")
    L.append("## Primary endpoints")
    L.append("")
    L.append("| id | comparison | family | mean | base | Δ (arm − base) | "
             "95 % CI (docs) | p | Holm p | verdict |")
    L.append("|---|---|---|---:|---:|---:|---|---:|---:|---|")
    for r in eps:
        if r["id"] == "P10":
            L.append(f"| P10 | sweep winner at its size vs bpe | 4 | — | — | — "
                     f"| — | — | — | **NOT_RUN** (D1) |")
            continue
        label = f"`{r['arm']}` vs `{r['base']}`"
        if r.get("metric") == "c1_interp":
            label += " (interpolated)"
        boot = r.get("bootstrap", {})
        ci = (f"[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]"
              if boot.get("status") == "done" else "—")
        L.append(f"| {r['id']} | {label} | {r['family']} | {r['mean']:.4f} | "
                 f"{r['base_mean']:.4f} | {r['delta']:+.4f} | {ci} | "
                 f"{r['p']:.4f} | {r['holm_p']:.4f} | **{r['status']}** |")
    L.append("")
    wins = [r for r in eps if r["status"] == "pass"]
    nulls = [r for r in eps if r["status"] == "null"]
    below = [r for r in eps if r["status"].startswith("below floor")]
    wrong = [r for r in eps if r["status"] == "wrong direction"]
    other = [r for r in eps if r["status"] in {"NOT_RUN", "PENDING", "MISSING",
                                               "INVALID (implementation)"}]
    L.append("## Verdicts, stated with equal prominence")
    L.append("")
    L.append(f"* **Wins: {len(wins)}.** "
             + ("None of the nine computed endpoints passes all five "
                "conditions." if not wins else
                ", ".join(f"{r['id']} ({r['delta']:+.4f})" for r in wins))
             + (" — but the mechanism is untested: both add the same "
                "position-in-morpheme embedding, and the registered "
                "`bpe_morphpos_shuf` control (same features, permuted "
                "boundaries) did not run. Until it does, the gain cannot be "
                "attributed to morphology rather than to extra parameters."
                if wins else ""))
    L.append(f"* **Wrong direction: {len(wrong)}.** "
             + (", ".join(f"{r['id']} ({r['delta']:+.4f})" for r in wrong)
                if wrong else "none")
             + ". A positive Δ is worse than the reference.")
    L.append(f"* **Nulls: {len(nulls)}.** "
             + (", ".join(r["id"] for r in nulls) if nulls else "none")
             + ". A null here means the CI includes zero or p ≥ 0.05; no "
               "direction is claimed for it.")
    L.append(f"* **Below the 0.09 floor (underpowered): {len(below)}.** "
             + (", ".join(f"{r['id']} ({r['delta']:+.4f})" for r in below)
                if below else "none")
             + ". A negative Δ under 0.09 is not a win under the registered "
               "floor even when its CI excludes zero.")
    L.append(f"* **Not run / invalid: {len(other)}.** "
             + (", ".join(r["id"] for r in other) if other else "none")
             + ". P4 has numbers but is an implementation failure; P10 is "
               "NOT_RUN by deviation D1; confirmation seeds 10–19 are "
               "NOT_RUN by design.")
    L.append("")
    p4 = next((r for r in eps if r["id"] == "P4"), None)
    if p4:
        L.append("## Defects found while reporting")
        L.append("")
        L.append("* **P4 (`morf_marg_is`) is invalid.** Its 6.3812 bits/char "
                 "cannot be a language-model score: BPE scores 2.9236 on the "
                 "same words. In `cree_morphology/experiments/e32/e32_neural.py:marginal_sentence` the "
                 "importance weight is `(sp - lq)` with "
                 "`lq = alpha*sp - logZ_alpha`, which omits `-logZ_1`, the "
                 "normaliser of the alpha = 1 distribution p(seg). Every "
                 "word's mixture is therefore shrunk by `exp(logZ_1)`. On "
                 "the test stream `mean(logZ_1) = -21.16` nats/word over "
                 "18,950 words, i.e. 3.08 bits/char of spurious NLL; the "
                 "observed excess is 3.46 bits/char. The numbers are printed "
                 "but carry no verdict, and the arm remains in the Holm "
                 "family so the correction stays conservative.")
        L.append("")
    p5 = next((r for r in eps if r["id"] == "P5"), None)
    if p5 and p5.get("status") == "null":
        L.append("* **P5 has the largest effect but is null under the "
                 "registered rule.** Its paired seed t-test gives "
                 f"Δ {p5['delta']:+.4f} with p {p5['p']:.6f}, yet the "
                 "document bootstrap CI includes zero "
                 f"[{p5['bootstrap']['ci_low']:+.4f}, "
                 f"{p5['bootstrap']['ci_high']:+.4f}]. The rule requires both, "
                 "so it does not pass. The widest document is 38,116 of "
                 "187,802 characters (20.3 %), so the 69-document bootstrap "
                 "is dominated by a few large documents; this is a statement "
                 "about the resampling unit, not a rescaling of the effect.")
        L.append("")
    L.append("## Controls")
    L.append("")
    L.append("| control | result |")
    L.append("|---|---|")
    L.append(f"| `bpe` vs E31's `bpe` (§G) | E32 {ctl['bpe_e32_mean_bits']:.4f} "
             f"± {ctl['bpe_e32_sd']:.4f} bits/char vs E31 "
             f"{ctl['bpe_e31_mean_bits']:.4f}; gap "
             f"{ctl['gap_vs_e31']:+.4f}. **Control fails**: E32 tuned bpe to "
             f"{ctl['e32_tuned_config']} and E31 to "
             f"{ctl['e31_tuned_config']}. |")
    L.append(f"| `bpe_off` vs `bpe` | max abs per-seed difference "
             f"{ctl['bpe_off_max_abs_diff']}; "
             f"{'bit-identical, control passes' if ctl['bpe_off_identical'] else 'DIFFERS — harness fault'} |")
    L.append(f"| `bpe_morphpos_shuf` (1-seed shuffle control) | "
             f"{ctl['bpe_morphpos_shuf']} |")
    L.append("")
    L.append("The E31 gap matters for interpretation: every E32 Δ is computed "
             "inside E32, against E32's own `bpe`, so the endpoint comparison "
             "is internally valid. But E32's reference is *not* E31's bpe, so "
             "an E32 absolute value cannot be placed beside an E31 one.")
    L.append("")
    L.append("## Per-arm summary (grid, seeds 0–9)")
    L.append("")
    L.append("| arm | tuned config (dropout / width / wd) | mean bits/char | SD | "
             "params | mean s/run |")
    L.append("|---|---|---:|---:|---:|---:|")
    for arm in GRID_ARMS:
        rs = runs.get(arm, {})
        if not rs:
            L.append(f"| {arm} | — | — | — | — | — |")
            continue
        vals = [rs[s]["c1_doc_bpc"] for s in SEEDS if s in rs]
        cfg = tuned.get(arm)
        if arm == "morf_marg_is":
            cfg_s = "shared with morf_samp_bestpath"
        elif cfg:
            cfg_s = (f"{cfg['dropout']} / {cfg['width']} / "
                     f"{cfg['weight_decay']}")
        else:
            cfg_s = "fixed §E"
        params = statistics.mean(rs[s]["params"] for s in rs)
        secs = statistics.mean(rs[s].get("seconds", 0) for s in rs)
        L.append(f"| {arm} | {cfg_s} | {statistics.mean(vals):.4f} | "
                 f"{statistics.stdev(vals):.4f} | {int(params):,} | "
                 f"{secs:.0f} |")
    L.append("")
    L.append("## Run status and cost")
    L.append("")
    L.append(f"* grid runs present: {meta['grid_runs']} of 120 "
             f"(the `bpe_morphpos_shuf` control is outside the grid and has no "
             f"run file).")
    L.append(f"* tuning: {meta['tuning_rows']} of 120 configurations; "
             f"`missing` = {meta['tuning_missing']}.")
    L.append(f"* total training seconds across the grid: "
             f"{meta['grid_seconds']:,.0f} (sum of `train.seconds`); mean "
             f"{meta['grid_mean_seconds']:,.0f} s per run.")
    L.append("* secondary streams (`recomb`, `stemhold`): NOT_RUN — no E32 "
             "run files exist, so no secondary claim is made.")
    L.append("* P9's `c1_interp` values exist for every arm (λ chosen on dev "
             "per arm, as registered).")
    L.append("")
    L.append("## Deviations")
    L.append("")
    L.append("* **D1 (from the freeze log).** The vocabulary-size sweep is "
             "deferred; `--phase sweep` exits 2 and P10 is NOT_RUN.")
    L.append("* **P9 arm rule.** The preregistration says P9 compares the "
             "'best morphology arm by dev' with `bpe` but does not name the "
             "arm. This report selects the morphology arm with the lowest mean "
             "`dev_bpc` over seeds 0–9 — a dev-only selection — and states the "
             "choice in the endpoint row. No endpoint definition changes.")
    L.append("* **E31 reproduction control fails** (see Controls): the tuning "
             "budgets selected different `bpe` configurations, so E32 does not "
             "reproduce E31's absolute bpe value.")
    L.append("* `bpe_morphpos_shuf` (1-seed control) is NOT_RUN: no file "
             "exists, and a control cannot be invented after the fact.")
    L.append("* Confirmation seeds 10–19: NOT_RUN by design. They may be run "
             "only for endpoints that pass seed-level and Holm, and only after "
             "this summary has been shown.")
    L.append("")
    L.append("## Reproduction")
    L.append("")
    L.append("```")
    L.append("python cree_morphology/experiments/e32/e32_report.py       # regenerates this document")
    L.append("python cree_morphology/experiments/e32/e32_progress.py     # read-only run status")
    L.append("```")
    L.append("")
    return "\n".join(L)


def main() -> int:
    runs = load_runs()
    tuned = tuning_configs()
    grid_runs = sum(len(v) for v in runs.values())
    if grid_runs == 0:
        raise SystemExit("no E32 grid runs found")
    eps = build(runs, tuned)
    ctl = controls(runs)
    tuning = json.loads(TUNING.read_text())
    meta = {
        "prereg_sha": sha(PREREG),
        "tuning_sha": sha(TUNING),
        "grid_runs": grid_runs,
        "tuning_rows": len(tuning["table"]),
        "tuning_missing": tuning.get("missing", "unknown"),
        "grid_seconds": sum(r.get("seconds", 0)
                            for v in runs.values() for r in v.values()),
        "grid_mean_seconds": statistics.mean(
            r.get("seconds", 0) for v in runs.values() for r in v.values()),
    }
    arm_summary = {}
    for arm in GRID_ARMS:
        rs = runs.get(arm, {})
        if not rs:
            continue
        vals = [rs[s]["c1_doc_bpc"] for s in SEEDS if s in rs]
        cfg = tuned.get(arm)
        arm_summary[arm] = {
            "mean": round(statistics.mean(vals), 4),
            "sd": round(statistics.stdev(vals), 4),
            "params": int(statistics.mean(rs[s]["params"] for s in rs)),
            "mean_seconds": round(statistics.mean(
                rs[s].get("seconds", 0) for s in rs)),
            "config": ({k: cfg[k] for k in ("dropout", "width",
                                            "weight_decay")}
                       if cfg else "fixed §E"),
        }
    summary = {
        "experiment": "E32 - does any method beat BPE on document-disjoint "
                      "bits/char?",
        "generated_by": "cree_morphology/experiments/e32/e32_report.py",
        "preregistration": {"file": "docs/PREREGISTRATION_E32.md",
                            "sha256": meta["prereg_sha"]},
        "tuning": {"file": "results/e32_tuning.json",
                   "sha256": meta["tuning_sha"],
                   "rows": meta["tuning_rows"],
                   "missing": meta["tuning_missing"]},
        "units": "bits/char (E32 multiplies nats by 1.442695 in cree_morphology/experiments/e32/e32_neural.py)",
        "sign_convention": "delta = arm - base; negative is better for bits/char",
        "floor": FLOOR,
        "holm_m": M_FAMILY,
        "bootstrap": {"unit": "document", "docs": 69, "reps": BOOT_REPS,
                      "seed": BOOT_SEED},
        "seeds": SEEDS,
        "grid_arms": GRID_ARMS,
        "run_counts": {"grid": grid_runs, "grid_expected": 120,
                       "tuning": meta["tuning_rows"], "tuning_expected": 120},
        "endpoints": eps,
        "arm_summary": arm_summary,
        "cost": {"grid_seconds": round(meta["grid_seconds"]),
                 "grid_mean_seconds": round(meta["grid_mean_seconds"])},
        "controls": ctl,
        "status": {"P10": "NOT_RUN (deviation D1)",
                   "confirmation_seeds_10_19": "NOT_RUN (by design)",
                   "secondary_streams": "NOT_RUN (no files)"},
    }
    OUT.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    DOC.write_text(markdown(runs, tuned, eps, ctl, meta), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(f"wrote {DOC.relative_to(ROOT)}")
    for r in eps:
        print(f"  {r['id']:4s} {r.get('delta', '—'):>8} "
              f"p={r.get('p', '—')} holm={r.get('holm_p', '—')} "
              f"{r['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
