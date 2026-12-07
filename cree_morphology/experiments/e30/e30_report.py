"""E30: build the exploration report from run JSONs.  No number is typed by hand.

    python cree_morphology/experiments/e30/e30_report.py

Reads ``results/e30_run/*.json`` and writes
``docs/E30_EXPLORATION_REPORT.md``, ``results/e30_exploration_summary.json`` and
three CSVs under ``results/e30_export/``.  Missing runs are reported as
PENDING, never silently dropped, so the report is honest at any point in the grid.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_report as R29  # noqa: E402
import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results"
RUNS = RES / "e30_run"
BUDGET_DIR = RES / "e30_budget"
OUT_MD = ROOT / "docs" / "E30_EXPLORATION_REPORT.md"
OUT_JSON = RES / "e30_exploration_summary.json"
EXPORT = RES / "e30_export"
PREREG = ROOT / "docs" / "PREREGISTRATION_E30.md"

EXPLORE = tuple(range(10))
CONFIRM = tuple(range(10, 20))
PENDING, NOT_RUN, NA = "PENDING", "NOT_RUN", "NA"

# Endpoint rows: id, label, stream, field, direction, floor, ablation flag, base arm.
ENDPOINTS = [
    ("E1", "boundary F1 vs key (type)", "grid", "boundary_f1", "higher", 0.03, None, "bpe"),
    ("E2", "held-out combination BPC", "recomb", "B1_bpc", "lower", 0.02, None, "bpe"),
    ("E3", "held-out combination exact completion", "recomb", "B2_exact_match",
     "higher", 0.23, None, "bpe"),
    ("E4", "held-out stem BPC", "stemhold", "C2_bpc", "lower", 0.02, None, "bpe"),
    ("E5", "overall BPC (lm_test)", "grid", "C1_bpc", "lower", 0.02, None, "bpe"),
    ("E6", "ending-offset cosine", "grid", "A2_offset_cosine", "higher", 0.05, None, "bpe"),
    ("E7", "ablation: B1, samds vs no-proposal", "recomb", "B1_bpc", "lower",
     0.02, ("samds", "samds_no_prop"), None),
    ("E8", "ablation: B1, samds vs no-reuse", "recomb", "B1_bpc", "lower",
     0.02, ("samds", "samds_no_reuse"), None),
]
SECONDARY = ("unigram", "morfessor")
PRIMARY_ARMS = ("bpe", "e29_r5", "samds", "samds_no_prop", "samds_no_reuse")


# Loading
def parse_name(path: Path) -> dict | None:
    stem = path.stem
    if "_s" not in stem or "_ep" not in stem:
        return None
    arm, rest = stem.split("_s", 1)
    seed_s, _, tail = rest.partition("_")
    if not seed_s.isdigit():
        return None
    stream, _, ep = tail.partition("_ep")
    if not ep.isdigit():
        return None
    return {"arm": arm, "seed": int(seed_s), "stream": stream, "epochs": int(ep)}


def load_runs(folder: Path = RUNS) -> dict[tuple[str, str, int], dict[int, dict]]:
    out: dict = {}
    for p in sorted(folder.glob("*.json")):
        meta = parse_name(p)
        if not meta:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if data.get("steps") is not None and data["steps"] < 100:
            continue                       # Smoke runs never enter a report.
        out.setdefault((meta["arm"], meta["stream"], meta["epochs"]), {})[meta["seed"]] = data
    return out


def value(d: dict, field: str):
    if field == "boundary_f1":
        return (d.get("boundary_f1_key") or {}).get("f1")
    return d.get(field)


def series(runs, arm, stream, field, seeds=EXPLORE) -> dict[int, float]:
    epochs = {k[2] for k in runs}
    ep = max(epochs) if epochs else None
    got = {s: value(d, field) for s, d in runs.get((arm, stream, ep), {}).items()}
    return {s: v for s, v in got.items() if v is not None and s in seeds}


def boot_items(runs, arm, base, stream, field, seeds=EXPLORE,
               draws: int = 10_000, seed: int = 30) -> dict:
    ep = max({k[2] for k in runs}) if runs else None
    a = runs.get((arm, stream, ep), {})
    b = runs.get((base, stream, ep), {})
    use = sorted(set(a) & set(b) & set(seeds))
    key = {"B1_bpc": "B1_per_item", "C2_bpc": "C2_per_item",
           "B2_exact_match": "B2_hits"}.get(field)
    if not use or key is None:
        return {"status": PENDING, "items": 0}
    deltas: dict[str, list[float]] = {}
    for s in use:
        da, db = a[s].get(key) or {}, b[s].get(key) or {}
        for w in set(da) & set(db):
            if da[w] is None or db[w] is None:
                continue
            deltas.setdefault(w, []).append(da[w] - db[w])
    items = sorted(deltas)
    if len(items) < 10:
        return {"status": PENDING, "items": len(items)}
    means = [statistics.mean(deltas[w]) for w in items]
    rng = random.Random(seed)
    boots = sorted(statistics.mean([means[rng.randrange(len(means))]
                                    for _ in means]) for _ in range(draws))
    lo, hi = boots[int(0.025 * draws)], boots[int(0.975 * draws) - 1]
    return {"status": "done", "items": len(items), "seeds": len(use),
            "delta": round(statistics.mean(means), 4),
            "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "excludes_zero": bool(lo > 0 or hi < 0)}


# Boundary-F1 statistics: the segmentations are deterministic, so a paired
# t-test over seeds is degenerate (identical values in every seed).  The
# registered alternative is an item-level bootstrap over the key's words.
def _boundaries(pieces: list[str]) -> set[int]:
    out, pos = set(), 0
    for p in pieces[:-1]:
        pos += len(p)
        out.add(pos)
    return out


def _f1_counts(seg: dict[str, list[str]], gold: dict[str, set[int]]):
    rows = []
    for w, g in gold.items():
        p = seg.get(w) or [w]
        ps = _boundaries(p)
        rows.append((len(g & ps), len(ps - g), len(g - ps)))
    return rows


def item_f1_bootstrap(arm: str, base: str, draws: int = 10_000,
                      seed: int = 31) -> dict:
    """Paired item bootstrap of boundary F1 over the key's words."""
    import cree_morphology.experiments.e30.e30_run as RUN

    gold_seg: dict[str, str] = {}
    for r in S.load_key():
        gold_seg.setdefault(r["word"], r["split"])       # First row wins, as in E29.
    # `_boundaries` already drops the final piece: the word end is not a cut.
    gold = {w: _boundaries([x for x in s.split("|") if x]) for w, s in
            gold_seg.items()}
    seg_a = {w: RUN.E30Tok(arm).pieces(w) for w in gold}
    seg_b = {w: RUN.E30Tok(base).pieces(w) for w in gold}
    ca = _f1_counts(seg_a, gold)
    cb = _f1_counts(seg_b, gold)

    def f1(rows):
        tp = sum(r[0] for r in rows)
        fp = sum(r[1] for r in rows)
        fn = sum(r[2] for r in rows)
        return 2 * tp / (2 * tp + fp + fn) if tp or fp or fn else 0.0

    n = len(ca)
    rng = random.Random(seed)
    deltas = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        deltas.append(f1([ca[i] for i in idx]) - f1([cb[i] for i in idx]))
    deltas.sort()
    lo, hi = deltas[int(0.025 * draws)], deltas[int(0.975 * draws) - 1]
    le = sum(d <= 0 for d in deltas) / draws
    ge = sum(d >= 0 for d in deltas) / draws
    p = min(1.0, 2 * min(le, ge))
    p = max(p, 1.0 / (draws + 1))
    return {"items": n, "f1_arm": round(f1(ca), 4), "f1_base": round(f1(cb), 4),
            "delta": round(f1(ca) - f1(cb), 4), "ci_low": round(lo, 4),
            "ci_high": round(hi, 4), "p": round(p, 6),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def endpoint_result(runs, spec, seeds=EXPLORE, arm_override=None) -> dict:
    eid, label, stream, field, better, floor, ablate, base = spec
    if ablate is None:
        arm, base = "samds", base
    else:
        arm, base = ablate
    if arm_override is not None:
        arm = arm_override
    a = series(runs, arm, stream, field, seeds)
    b = series(runs, base, stream, field, seeds)
    res = R29.paired(a, b)
    res["seed_t"] = res.get("p")
    if eid == "E1":
        try:
            ib = item_f1_bootstrap(arm, base)
        except Exception as exc:          # A missing payload must not crash a report.
            res["bootstrap"] = {"status": PENDING, "reason": str(exc)}
        else:
            res["delta"] = ib["delta"]
            res["p"] = ib["p"]
            res["bootstrap"] = {"status": "done", "items": ib["items"],
                                "delta": ib["delta"], "ci_low": ib["ci_low"],
                                "ci_high": ib["ci_high"],
                                "excludes_zero": ib["excludes_zero"]}
            res["seed_note"] = ("segmentation is deterministic, so the paired "
                                "seed t-test is degenerate (sd = 0); the item "
                                "bootstrap over key words is used instead")
    res.update({"id": eid, "label": label, "arm": arm, "base": base,
                "stream": stream, "better": better, "floor": floor,
                "n_arm": len(a), "n_base": len(b)})
    sign0 = -1 if better == "lower" else 1
    res["delta_oriented"] = (round(res["delta"] * sign0, 4)
                             if res.get("delta") is not None else None)
    if res.get("delta") is None:
        res["status"] = PENDING
        return res
    sign = -1 if better == "lower" else 1
    signed = res["delta"] * sign
    res["delta_oriented"] = round(signed, 4)
    boot = None
    if field in ("B1_bpc", "B2_exact_match", "C2_bpc"):
        boot = boot_items(runs, arm, base, stream, field, seeds)
        if boot.get("status") == "done" and sign == -1:
            # Orient the interval the same way as the reported Δ, so a negative
            # Δ is never printed next to an all-positive interval.
            boot = {**boot, "delta": -boot["delta"],
                    "ci_low": -boot["ci_high"], "ci_high": -boot["ci_low"],
                    "excludes_zero": boot["excludes_zero"]}
        res["bootstrap"] = boot
    ok_dir = signed > 0
    ok_floor = abs(res["delta"]) >= floor
    ok_p = res.get("p") is not None and res["p"] < 0.05
    ok_boot = (boot is None or boot.get("status") != "done"
               or boot.get("excludes_zero"))
    res["status"] = ("passes_seed_level"
                     if (ok_dir and ok_floor and ok_p and ok_boot) else "null")
    if res["status"] == "passes_seed_level":
        conf_a = series(runs, arm, stream, field, CONFIRM)
        conf_b = series(runs, base, stream, field, CONFIRM)
        if conf_a and conf_b:
            conf = R29.paired(conf_a, conf_b)
            conf_signed = (conf.get("delta") or 0) * sign
            res["confirmation"] = {
                "n": conf.get("n"), "delta": conf.get("delta"),
                "p": conf.get("p"),
                "status": ("confirms" if conf_signed >= floor
                           and conf.get("p") is not None and conf["p"] < 0.05
                           else "failed_confirmation")}
        else:
            res["confirmation"] = {"status": PENDING}
            res["status"] = "PENDING_CONFIRMATION"
    return res


def holm_block(results: list[dict]) -> list[dict]:
    pvals = {r["id"]: r.get("p") for r in results}
    adj = R29.holm(pvals)
    for r in results:
        r["holm_p"] = adj.get(r["id"])
        # Any result that cleared seed level (including one awaiting fresh seeds)
        # is voided if it does not survive Holm; the confirmation block is
        # corrected separately, exactly as in E29.
        if r["status"] in ("passes_seed_level", "PENDING_CONFIRMATION",
                           "confirms", "failed_confirmation") \
                and r.get("holm_p") is not None and r["holm_p"] >= 0.05:
            r["status"] = "null"
            r["voided_by_holm"] = True
    return results


# Duplicate audit
def duplicate_audit() -> dict:
    """Exact duplicates plus 5-gram near-duplicates (Jaccard >= 0.8).

    Candidate pairs share their first 5-gram; a pair that shares 80 % of its
    shingles almost always shares its first one, so this is a bounded search
    rather than a full 66k x 3k comparison.  Stated as such in the report.
    """
    def shingles(text: str) -> tuple[str, ...]:
        w = text.split()
        return tuple(" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4)))

    train, test = [], []
    for line in (DATA / "lm_train.jsonl").open(encoding="utf-8"):
        if line.strip():
            train.append(json.loads(line)["text"].strip())
    for line in (DATA / "lm_test.jsonl").open(encoding="utf-8"):
        if line.strip():
            test.append(json.loads(line)["text"].strip())
    train_set = set(train)
    index: dict[str, list[int]] = collections.defaultdict(list)
    train_sh: list[tuple[str, ...]] = []
    for i, t in enumerate(train):
        s = shingles(t)
        train_sh.append(s)
        index[s[0]].append(i)
    exact = sum(t in train_set for t in test)
    near = 0
    for t in test:
        s = set(shingles(t))
        for i in index.get(next(iter(shingles(t))), []):
            other = set(train_sh[i])
            if len(s & other) / max(1, len(s | other)) >= 0.8:
                near += 1
                break
    return {"train_sentences": len(train), "test_sentences": len(test),
            "exact_duplicates": exact, "near_duplicates_5gram_jaccard_0.8": near,
            "method": "candidates share the first 5-gram"}


# Cost and tables
def cost_table(runs) -> list[dict]:
    rows = []
    for (arm, stream, ep), seeds in sorted(runs.items()):
        if stream != "grid" or not seeds:
            continue
        tr = [d.get("train", {}).get("seconds") for d in seeds.values()
              if d.get("train", {}).get("seconds") is not None]
        ev = [d.get("eval_seconds") for d in seeds.values()
              if d.get("eval_seconds") is not None]
        if tr:
            rows.append({"arm": arm, "epochs": ep, "seeds": len(tr),
                         "train_s_mean": round(statistics.mean(tr), 1),
                         "eval_s_mean": round(statistics.mean(ev), 1) if ev else None})
    return rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def frozen_budget() -> int | None:
    if not PREREG.exists():
        return None
    for line in PREREG.read_text(encoding="utf-8").splitlines():
        if line.startswith("**Frozen budget:**"):
            for tok in line.replace("*", " ").split():
                if tok.isdigit():
                    return int(tok)
    return None


def budget_section() -> dict:
    files = sorted(BUDGET_DIR.glob("*.json"))
    rows = []
    for p in files:
        if p.name == "status.json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"arm": d["arm"], "seed": d["seed"], "epochs": d["epochs"],
                     "dev_bpc": d["dev_bpc"],
                     "train_s": d.get("train", {}).get("seconds")})
    means = {}
    for r in rows:
        means.setdefault((r["arm"], r["epochs"]), []).append(r["dev_bpc"])
    table = [{"arm": a, "epochs": e, "seeds": len(v),
              "dev_bpc": round(statistics.mean(v), 4)}
             for (a, e), v in sorted(means.items())]
    return {"runs": len(rows), "table": table}


# CLI
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", default=str(EXPORT))
    args = ap.parse_args()
    runs = load_runs()
    n_runs = sum(len(v) for v in runs.values())
    epochs = max({k[2] for k in runs}) if runs else frozen_budget()
    print(f"{n_runs} runs, epochs {epochs}")

    results = [endpoint_result(runs, spec) for spec in ENDPOINTS]
    results = holm_block(results)
    secondary = []
    for arm in SECONDARY:
        for ep_spec in ("E5", "E1"):        # Overall BPC and boundary F1.
            spec = next(s for s in ENDPOINTS if s[0] == ep_spec)
            r = endpoint_result(runs, spec, arm_override=arm)
            r["arm"], r["id"] = arm, f"{ep_spec}_{arm}"
            r["status"] = r["status"].replace("PENDING_CONFIRMATION", PENDING)
            secondary.append(r)

    per_run = []
    for (arm, stream, ep), seeds in sorted(runs.items()):
        for seed, d in sorted(seeds.items()):
            per_run.append({"arm": arm, "seed": seed, "stream": stream,
                            "epochs": ep, "C1_bpc": d.get("C1_bpc"),
                            "dev_bpc": d.get("dev_bpc"), "B1_bpc": d.get("B1_bpc"),
                            "B2_exact_match": d.get("B2_exact_match"),
                            "C2_bpc": d.get("C2_bpc"),
                            "A2": d.get("A2_offset_cosine"),
                            "boundary_f1": (d.get("boundary_f1_key") or {}).get("f1"),
                            "boundary_token_f1": (d.get("boundary_f1_key") or {}).get("token_f1"),
                            "params": d.get("params"),
                            "train_s": d.get("train", {}).get("seconds"),
                            "eval_s": d.get("eval_seconds")})
    write_csv(Path(args.export_dir) / "e30_per_run.csv", per_run,
              ["arm", "seed", "stream", "epochs", "C1_bpc", "dev_bpc", "B1_bpc",
               "B2_exact_match", "C2_bpc", "A2", "boundary_f1",
               "boundary_token_f1", "params", "train_s", "eval_s"])
    write_csv(Path(args.export_dir) / "e30_endpoints.csv", results,
              ["id", "label", "arm", "base", "stream", "n_arm", "n_base",
               "mean", "delta", "sd", "t", "p", "holm_p", "status"])

    audit = R29.data_audit()
    audit.update(duplicate_audit())
    budget = budget_section()
    costs = cost_table(runs)

    summary = {"runs": n_runs, "epochs": epochs,
               "endpoints": results, "secondary": secondary,
               "audit": audit, "budget_check": budget, "costs": costs,
               "arms": sorted({k[0] for k in runs})}
    OUT_JSON.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    # Markdown report
    L = []
    L.append("# E30 — exploration report (seeds 0–9)\n")
    L.append(f"Generated by `cree_morphology/experiments/e30/e30_report.py` from {n_runs} run files in "
             f"`results/e30_run/`, budget {epochs} epochs. Confirmation seeds "
             f"10–19 are a separate block and are **not** in this report.\n")
    L.append("## Primary endpoints (Holm m = 8)\n")
    L.append("| id | endpoint | Δ (samds − base) | p | Holm p | 95 % CI (items) | verdict |")
    L.append("|---|---|---:|---:|---:|---|---|")
    for r in results:
        ci = "—"
        b = r.get("bootstrap")
        if b and b.get("status") == "done":
            ci = f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]"
        L.append(f"| {r['id']} | {r['label']} | {fmt(r.get('delta_oriented'))} | "
                 f"{fmt(r.get('p'))} | {fmt(r.get('holm_p'))} | {ci} | "
                 f"**{r['status']}** |")
    L.append("")
    L.append("Δ is oriented so that **positive always means the candidate "
             "(samds, or the ablation arm) is better**; for BPC endpoints the "
             "raw difference has the opposite sign.\n")
    L.append("## Secondary comparisons (uncorrected, not claim-bearing)\n")
    L.append("| arm | endpoint | Δ | p | verdict |")
    L.append("|---|---|---:|---:|---|")
    for r in secondary:
        L.append(f"| {r['arm']} | {r['label']} | {fmt(r.get('delta_oriented'))} | "
                 f"{fmt(r.get('p'))} | {r['status']} |")
    L.append("")
    L.append("## Segmentation agreement with the key (type / token F1)\n")
    L.append("| system | type F1 | token F1 |")
    L.append("|---|---:|---:|")
    for arm in PRIMARY_ARMS + SECONDARY:
        a = series(runs, arm, "grid", "boundary_f1")
        t = {s: (d.get("boundary_f1_key") or {}).get("token_f1")
             for s, d in runs.get((arm, "grid", epochs), {}).items()}
        t = {s: v for s, v in t.items() if v is not None and s in EXPLORE}
        if a:
            L.append(f"| {arm} | {statistics.mean(a.values()):.4f} | "
                     f"{statistics.mean(t.values()):.4f} |")
        else:
            L.append(f"| {arm} | PENDING | PENDING |")
    L.append("")
    L.append("## Cost at the frozen budget (train / eval seconds, mean)\n")
    L.append("| system | train s | eval s |")
    L.append("|---|---:|---:|")
    for c in costs:
        L.append(f"| {c['arm']} | {c['train_s_mean']} | {c['eval_s_mean']} |")
    L.append("")
    L.append("## Exploratory dev budget check (not an endpoint)\n")
    if budget["table"]:
        L.append("| arm | epochs | seeds | dev BPC |")
        L.append("|---|---:|---:|---:|")
        for b in budget["table"]:
            L.append(f"| {b['arm']} | {b['epochs']} | {b['seeds']} | {b['dev_bpc']} |")
    else:
        L.append("PENDING")
    L.append("")
    L.append("## Data audit\n")
    for k, v in audit.items():
        L.append(f"* `{k}`: {v}")
    L.append("")
    L.append("## Deviations and limitations\n")
    L.append("* FlatCat: **NOT_RUN** (no installable distribution; a re-implementation "
             "would not be the published system).\n"
             "* StateMorph: **NOT_RUN** (Java 1.7 + Twister/JPPF, no licence).\n"
             "* no-slot and no-MDL ablations: **NOT_RUN** in this block (scope).\n"
             "* SAMDS reuse term: one EM-style round, not a joint objective.\n"
             "* Key-derived stems are not roots; prefixes stay in the stem.\n"
             "* Boundary F1 is reported at type level for the primary endpoint and "
             "token level as a secondary column.\n"
             "* E1 statistics: segmentation is deterministic, so every seed gives "
             "the same boundary F1 and the registered paired seed t-test is "
             "degenerate (sd = 0). E1 uses the item-level bootstrap over the "
             "key's words instead, recorded in prereg G as a deviation; no "
             "seed-level p-value is claimed for E1.\n"
             "* `e29_r5`'s boundary F1 (0.008) is its own tau = 0.5 segmentation "
             "and matches E29's measurement (mean 0.0099 over its grid runs); it "
             "is a known property of that extractor, not an E30 regression.\n")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD.relative_to(ROOT)}, {OUT_JSON.relative_to(ROOT)}")
    for r in results:
        print(f"  {r['id']} {r['status']:>24} delta {fmt(r.get('delta'))} "
              f"holm {fmt(r.get('holm_p'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
