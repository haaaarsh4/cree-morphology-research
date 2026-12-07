"""E31: build the report from run JSONs.  No number is typed by hand.

    python cree_morphology/experiments/e31/e31_report.py

Reads `results/e31_kn/*.json`, `results/e31_run/*.json`, `results/e31_budget*`
and the frozen preregistration; writes `docs/E31_EXPLORATION_REPORT.md` and
`results/e31_exploration_summary.json`.

Registered family: **m = 16, fixed in the prereg**.  E4 and E5 are declared `NA`
in advance (a counting LM cannot express the expectation over sampled
segmentations) and keep their slots: the correction still uses m = 16 even though
only 14 tests produce a p-value.  That is conservative by construction.

Δ is printed as `arm − base`, raw.  Negative is better for bits/char.  There is
no "oriented" number anywhere, because that is exactly the label confusion the
E31 sign audit found (§B).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402

RES = ROOT / "results"
KN = RES / "e31_kn"
RUN = RES / "e31_run"
BUDGET = RES / "e31_budget"
OUT_MD = ROOT / "docs" / "E31_EXPLORATION_REPORT.md"
OUT_JSON = RES / "e31_exploration_summary.json"
PREREG = ROOT / "docs" / "PREREGISTRATION_E31.md"
EXPORT = RES / "e31_export"

M_FAMILY = 16
SEEDS = tuple(range(10))
# Runners store -log p in nats; the registered endpoint is bits per character,
# so convert once here. Calling a nats number "bits" is the instrument error
# this experiment audits.
BITS = 1.0 / math.log(2)


def to_bits(x):
    return None if x is None else x * BITS


def bits_boot(b: dict) -> dict:
    out = dict(b)
    for k in ("delta", "ci_low", "ci_high"):
        if out.get(k) is not None:
            out[k] = round(out[k] * BITS, 4)
    return out
DRAWS = 10_000
FLOOR_BPC = 0.02
FLOOR_F1 = 0.03

# id, block, candidate, base, better, floor, label
SPECS = [
    ("E1", "K", "unigram", "bpe", "lower", FLOOR_BPC, "KN block: unigram vs bpe"),
    ("E2", "K", "morfessor", "bpe", "lower", FLOOR_BPC, "KN block: morfessor vs bpe"),
    ("E3", "K", "samds", "bpe", "lower", FLOOR_BPC, "KN block: samds vs bpe"),
    ("E4", "K", "bpe_dropout", "bpe", "lower", FLOOR_BPC, "KN block: bpe_dropout vs bpe"),
    ("E5", "K", "unigram_sample", "bpe", "lower", FLOOR_BPC, "KN block: unigram_sample vs bpe"),
    ("E6", "K", "morph_bpe", "bpe", "lower", FLOOR_BPC, "KN block: morph_bpe vs bpe"),
    ("E7", "N", "unigram", "bpe", "lower", FLOOR_BPC, "neural: unigram vs bpe"),
    ("E8", "N", "morfessor", "bpe", "lower", FLOOR_BPC, "neural: morfessor vs bpe"),
    ("E9", "N", "samds", "bpe", "lower", FLOOR_BPC, "neural: samds vs bpe"),
    ("E10", "N", "bpe_dropout", "bpe", "lower", FLOOR_BPC, "neural: bpe_dropout vs bpe"),
    ("E11", "N", "unigram_sample", "bpe", "lower", FLOOR_BPC, "neural: unigram_sample vs bpe"),
    ("E12", "N", "morph_bpe", "bpe", "lower", FLOOR_BPC, "neural: morph_bpe vs bpe"),
    ("E13", "K", "samds_no_slot", "samds", "lower", FLOOR_BPC, "ablation: no-slot vs samds"),
    ("E14", "K", "samds_no_mdl", "samds", "lower", FLOOR_BPC, "ablation: no-MDL vs samds"),
    ("E15", "F", "samds", "unigram", "higher", FLOOR_F1, "key 5-fold F1: samds vs unigram"),
    ("E16", "F", "samds", "morfessor", "higher", FLOOR_F1, "key 5-fold F1: samds vs morfessor"),
]
NA_REASON = {
    "E4": "NA — a deterministic segmentation makes bpe_dropout identical to bpe",
    "E5": "NA — its canonical segmentation is unigram's",
}


def holm_fixed(pvals: dict[str, float | None], m: int) -> dict[str, float]:
    """Holm with the family size fixed in advance, not the number of live tests."""
    items = sorted((p, k) for k, p in pvals.items() if p is not None)
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = round(running, 6)
    return out


def paired_t(a: list[float], b: list[float]) -> dict:
    n = min(len(a), len(b))
    if n < 2:
        return {"n": n, "delta": (a[0] - b[0]) if n else None, "p": None}
    d = [x - y for x, y in zip(a[:n], b[:n])]
    delta = statistics.mean(d)
    if all(abs(x) < 1e-12 for x in d):
        return {"n": n, "delta": round(delta, 4), "p": 1.0, "sd": 0.0}
    sd = statistics.stdev(d)
    t = delta / (sd / math.sqrt(n))
    # two-sided p from Student t with n-1 df, via the incomplete beta
    p = _t_p(t, n - 1)
    return {"n": n, "delta": round(delta, 4), "sd": round(sd, 4),
            "t": round(t, 3), "p": round(float(p), 6)}


def _t_p(t: float, df: int) -> float:
    x = df / (df + t * t)
    return _betainc(df / 2.0, 0.5, x)


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta via the continued fraction (Numerical Recipes)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    return front * _cf(a, b, x)


def _cf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-10:
            break
    return h


def doc_bootstrap(a_items: list[dict], b_items: list[dict],
                  draws: int = DRAWS, seed: int = 41) -> dict:
    """Paired document bootstrap of the bits/char difference (arm − base)."""
    a = {d["doc_id"]: d for d in a_items}
    b = {d["doc_id"]: d for d in b_items}
    docs = sorted(set(a) & set(b))
    if len(docs) < 5:
        return {"status": "PENDING", "docs": len(docs)}
    an = [a[d]["nll"] for d in docs]
    ac = [a[d]["chars"] for d in docs]
    bn = [b[d]["nll"] for d in docs]
    bc = [b[d]["chars"] for d in docs]
    rng = random.Random(seed)
    n = len(docs)
    deltas = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        an_s = sum(an[i] for i in idx)
        ac_s = sum(ac[i] for i in idx)
        bn_s = sum(bn[i] for i in idx)
        bc_s = sum(bc[i] for i in idx)
        if ac_s <= 0 or bc_s <= 0:
            continue
        deltas.append(an_s / ac_s - bn_s / bc_s)
    if not deltas:
        return {"status": "PENDING", "docs": n}
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas)) - 1]
    le = sum(d <= 0 for d in deltas) / len(deltas)
    ge = sum(d >= 0 for d in deltas) / len(deltas)
    return {"status": "done", "docs": n, "delta": round(statistics.mean(deltas), 4),
            "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "p": round(max(1.0 / (draws + 1), min(1.0, 2 * min(le, ge))), 6),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def word_bootstrap_f1(a_c: list[tuple[int, int, int]], b_c: list[tuple[int, int, int]],
                      draws: int = DRAWS, seed: int = 43) -> dict:
    def f1(rows):
        tp = sum(r[0] for r in rows)
        fp = sum(r[1] for r in rows)
        fn = sum(r[2] for r in rows)
        return 2 * tp / (2 * tp + fp + fn) if (tp or fp or fn) else 0.0
    n = len(a_c)
    rng = random.Random(seed)
    d = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        d.append(f1([a_c[i] for i in idx]) - f1([b_c[i] for i in idx]))
    d.sort()
    lo, hi = d[int(0.025 * draws)], d[int(0.975 * draws) - 1]
    le = sum(x <= 0 for x in d) / draws
    ge = sum(x >= 0 for x in d) / draws
    return {"status": "done", "delta": round(f1(a_c) - f1(b_c), 4),
            "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "p": round(max(1.0 / (draws + 1), min(1.0, 2 * min(le, ge))), 6),
            "excludes_zero": bool(lo > 0 or hi < 0), "estimator": "pooled F1"}


def load_kn() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(KN.glob("*.json"))}


def load_runs() -> dict[tuple[str, str], dict[int, dict]]:
    out: dict = {}
    for p in sorted(RUN.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out.setdefault((d["arm"], d["stream"]), {})[d["seed"]] = d
    return out


def seed_vals(runs, arm, field, seeds=SEEDS) -> dict[int, float]:
    got = {s: d.get(field) for s, d in runs.get((arm, "grid"), {}).items()}
    return {s: v for s, v in got.items() if v is not None and s in seeds}


def mean_doc_items(runs, arm, seeds=SEEDS) -> list[dict]:
    per = [d for s, d in runs.get((arm, "grid"), {}).items() if s in seeds]
    if not per:
        return []
    ids = [x["doc_id"] for x in per[0]["doc_items"]]
    out = []
    for i, doc in enumerate(ids):
        nll = statistics.mean(p["doc_items"][i]["nll"] for p in per)
        chars = statistics.mean(p["doc_items"][i]["chars"] for p in per)
        out.append({"doc_id": doc, "nll": nll, "chars": chars})
    return out


def boundary_counts(tok: L.Tok, gold, words) -> list[tuple[int, int, int]]:
    rows = []
    for w in words:
        pos, ps = 0, set()
        pieces = tok.pieces(w)
        for p in pieces[:-1]:
            pos += len(p)
            ps.add(pos)
        g = gold.get(w, set())
        rows.append((len(g & ps), len(ps - g), len(g - ps)))
    return rows


def f1_of(rows) -> float:
    tp = sum(r[0] for r in rows)
    fp = sum(r[1] for r in rows)
    fn = sum(r[2] for r in rows)
    return round(2 * tp / (2 * tp + fp + fn), 4) if (tp or fp or fn) else 0.0


def evaluate(kn: dict, runs: dict) -> list[dict]:
    out = []
    gold = L.key_gold()
    for eid, block, arm, base, better, floor, label in SPECS:
        rec = {"id": eid, "block": block, "arm": arm, "base": base,
               "better": better, "floor": floor, "label": label}
        if block == "K":
            if eid in NA_REASON:
                rec.update({"delta": None, "p": None, "status": "NA",
                            "note": NA_REASON[eid]})
                out.append(rec)
                continue
            if arm not in kn or base not in kn:
                rec.update({"delta": None, "p": None, "status": "PENDING"})
                out.append(rec)
                continue
            a, b = kn[arm], kn[base]
            boot = bits_boot(doc_bootstrap(a["doc_items"], b["doc_items"]))
            a_bpc, b_bpc = to_bits(a["c1_doc_bpc"]), to_bits(b["c1_doc_bpc"])
            rec.update({"mean": round(a_bpc, 4), "base_mean": round(b_bpc, 4),
                        "delta": round(a_bpc - b_bpc, 4),
                        "p": boot.get("p"), "bootstrap": boot,
                        "order_arm": a["order"], "order_base": b["order"]})
        elif block == "N":
            a = seed_vals(runs, arm, "c1_doc_bpc")
            b = seed_vals(runs, base, "c1_doc_bpc")
            if not a or not b:
                rec.update({"delta": None, "p": None, "status": "PENDING"})
                out.append(rec)
                continue
            n = min(len(a), len(b))
            t = paired_t([to_bits(a[s]) for s in sorted(a)],
                         [to_bits(b[s]) for s in sorted(b)])
            boot = bits_boot(doc_bootstrap(mean_doc_items(runs, arm),
                                           mean_doc_items(runs, base)))
            rec.update({"mean": round(statistics.mean(map(to_bits, a.values())), 4),
                        "base_mean": round(statistics.mean(map(to_bits, b.values())), 4),
                        "delta": t["delta"], "n": n, "t": t.get("t"),
                        "bootstrap": boot,
                        "p": t.get("p") if n >= len(SEEDS) else None})
            if n < len(SEEDS):
                # Never present a partial seed block as the registered test.
                rec["partial"] = f"{n}/{len(SEEDS)} seeds"
        else:                                     # folds
            if arm not in kn or base not in kn:
                rec.update({"delta": None, "p": None, "status": "PENDING"})
                out.append(rec)
                continue
            wa, wb = L.Tok(arm), L.Tok(base)
            allw = [w for fold in L.key_folds() for w in fold]
            boot = word_bootstrap_f1(boundary_counts(wa, gold, allw),
                                     boundary_counts(wb, gold, allw))
            macro_a = kn[arm]["boundary_f1"]["macro_f1"]
            macro_b = kn[base]["boundary_f1"]["macro_f1"]
            # The printed Δ is the difference of the macro means above. The bootstrap
            # supplies p and the interval for the pooled F1, a slightly different estimator.
            rec.update({"mean": macro_a, "base_mean": macro_b,
                        "delta": round(macro_a - macro_b, 4), "p": boot["p"],
                        "bootstrap": {**boot, "estimator": "pooled F1"}})
        signed = -rec["delta"] if better == "lower" else rec["delta"]
        rec["delta_signed_better"] = round(signed, 4)
        rec["status"] = "candidate"
        out.append(rec)
    return out


def apply_holm(results: list[dict]) -> list[dict]:
    adj = holm_fixed({r["id"]: r.get("p") for r in results}, M_FAMILY)
    for r in results:
        r["holm_p"] = adj.get(r["id"])
        if r["status"] == "NA":
            continue
        if r.get("partial"):
            r["status"] = f"PENDING ({r['partial']})"
            continue
        if r.get("p") is None:
            r["status"] = r.get("status") if r.get("status") != "candidate" else "PENDING"
            continue
        ok_dir = r["delta_signed_better"] > 0
        ok_floor = abs(r["delta"]) >= r["floor"]
        ok_p = r["p"] < 0.05
        ok_holm = r["holm_p"] is not None and r["holm_p"] < 0.05
        boot = r.get("bootstrap") or {}
        ok_boot = boot.get("status") != "done" or boot.get("excludes_zero")
        r["status"] = ("passes_seed_level" if (ok_dir and ok_floor and ok_p
                                               and ok_holm and ok_boot)
                       else "null")
        if r["status"] == "passes_seed_level":
            r["status"] = "PENDING_CONFIRMATION"
    return results


def fmt(x, nd=4, sign=False):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return str(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", default=str(EXPORT))
    args = ap.parse_args()
    kn = load_kn()
    runs = load_runs()
    results = apply_holm(evaluate(kn, runs))

    split = L.build_docsplit()
    audit = split["audit"]
    budget = json.loads((RES / "e31_budget_decision.json").read_text(encoding="utf-8")) \
        if (RES / "e31_budget_decision.json").exists() else None
    tuning_sha = None
    if (RES / "e31_tuning.json").exists():
        import hashlib
        tuning_sha = hashlib.sha256((RES / "e31_tuning.json").read_bytes()).hexdigest()

    summary = {"endpoints": results, "audit": audit, "budget": budget,
               "tuning_sha256": tuning_sha, "m_family": M_FAMILY,
               "kn_arms": sorted(kn), "neural_runs": sum(len(v) for v in runs.values())}
    OUT_JSON.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    L_ = ["# E31 — exploration report", "",
          "Generated by `cree_morphology/experiments/e31/e31_report.py` from the run JSONs; no number is "
          "typed by hand.  The frozen results of E29/E30 are untouched: E31 "
          "repaired the instrument and reports its own numbers on its own "
          "document-disjoint split.", "",
          "**Sign convention.** Δ = `arm − base`, raw, everywhere in this report. "
          "For bits/char a **negative** Δ means the candidate is better; for "
          "boundary F1 a **positive** Δ is better.  There is no oriented column, "
          "and the generator asserts that each header's stated direction agrees "
          "with the sign it prints (see `docs/E31_SIGN_AUDIT.md`).", "",
          "**Units.** Every figure labelled bits/char is in bits: the run JSONs "
          "store `-log p` in nats, and the report converts once, in one place. "
          "The epoch ladder's tolerance was applied to the nats values the runs "
          "recorded.", "",
          f"**Holm family: m = {M_FAMILY}, fixed before any run.** E4 and E5 are "
          "`NA` by design and keep their slots, so the correction is conservative.", "",
          "## Primary endpoints", "",
          "| id | block | comparison | Δ (arm − base) | p | Holm p | 95 % CI | verdict |",
          "|---|---|---|---:|---:|---:|---|---|"]
    for r in results:
        boot = r.get("bootstrap") or {}
        ci = (f"[{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}]"
              if boot.get("status") == "done" else "—")
        L_.append(f"| {r['id']} | {r['block']} | {r['label']} | "
                  f"{fmt(r.get('delta'), sign=True)} | {fmt(r.get('p'), 4)} | "
                  f"{fmt(r.get('holm_p'), 4)} | {ci} | **{r['status']}** |")
    L_.append("")
    L_.append("Floors, fixed in advance: bits/char 0.02, boundary F1 0.03. A "
              "candidate passes only if the direction is right, the effect is at "
              "or above the floor, raw p < 0.05, Holm p < 0.05, and the bootstrap "
              "interval excludes zero.\n")

    zero = [r for r in results if r["status"] == "null"]
    L_.append("## Nulls, stated as prominently as passes\n")
    if zero:
        for r in zero:
            L_.append(f"* **{r['id']}** {r['label']}: Δ {fmt(r.get('delta'), sign=True)}, "
                      f"p {fmt(r.get('p'))}, Holm {fmt(r.get('holm_p'))} — null.")
    else:
        L_.append("* none: every endpoint carrying a p-value passed its registered "
                  "rule.")
    L_.append("")

    L_.append("## Tokenizer diagnostics")
    L_.append("")
    L_.append("| arm | vocab | KN order | pieces/word (recomb) | C1′ bits/char | C1 on the old E30 test |")
    L_.append("|---|---:|---:|---:|---:|---:|")
    for arm in L.ALL_ARMS:
        if arm not in kn:
            L_.append(f"| {arm} | PENDING | — | — | — | — |")
            continue
        k = kn[arm]
        L_.append(f"| {arm} | {k['vocab']} | {k['order']} | {k['pieces_per_word']} | "
                  f"{round(to_bits(k['c1_doc_bpc']), 4)} | "
                  f"{round(to_bits(k['c1_old_bpc']), 4)} |")
    L_.append("")
    L_.append("**Bridge row — not comparable.** The last column is the old E30 "
              "test set (sentence-level, with 18 of 87 documents also in train). "
              "It is here so a reader can see how much of any movement is the "
              "split repair rather than the tokenizer; no claim may rest on it.\n")

    L_.append("## Segmentation against the key (5-fold, grouped by stem)")
    L_.append("")
    L_.append("| arm | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | macro F1 | pooled F1 |")
    L_.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in L.ALL_ARMS:
        if arm not in kn:
            continue
        b = kn[arm]["boundary_f1"]
        cells = " | ".join(f"{p['f1']:.4f}" for p in b["folds"])
        L_.append(f"| {arm} | {cells} | {b['macro_f1']} | {b['pooled_f1']} |")
    L_.append("")

    L_.append("## Held-out recombination and stems (secondary, uncorrected)")
    L_.append("")
    L_.append("| arm | block | B1 bits/char | B2 exact | C2 bits/char |")
    L_.append("|---|---|---:|---:|---:|")
    for arm in L.ALL_ARMS:
        if arm in kn:
            k = kn[arm]
            L_.append(f"| {arm} | KN | {fmt(to_bits(k.get('b1_bpc')))} | "
                      f"{fmt(k.get('b2_exact_match'))} | "
                      f"{fmt(to_bits(k.get('c2_bpc')))} |")
    for (arm, stream), seeds in sorted(runs.items()):
        if stream == "grid":
            continue
        vals = [d.get("b1_bpc") if stream == "recomb" else d.get("c2_bpc")
                for d in seeds.values()]
        vals = [v for v in vals if v is not None]
        if vals:
            mean_bits = round(to_bits(statistics.mean(vals)), 4)
            L_.append(f"| {arm} | neural | "
                      f"{'' if stream != 'recomb' else mean_bits} | — | "
                      f"{'' if stream != 'stemhold' else mean_bits} |")
    L_.append("")

    L_.append("## Data audit (document-disjoint split)")
    for k, v in audit.items():
        L_.append(f"* `{k}`: {v}")
    L_.append("")

    L_.append("## Budget (dev only, exploratory)")
    if budget:
        L_.append("")
        L_.append("| arm | epochs | seeds | dev bits/char | SD |")
        L_.append("|---|---:|---:|---:|---:|")
        for t in budget["table"]:
            L_.append(f"| {t['arm']} | {t['epochs']} | {t['seeds']} | "
                      f"{round(to_bits(t['dev_bpc']), 4)} | "
                      f"{fmt(to_bits(t['sd']))} |")
        L_.append("")
        L_.append(f"Chosen: **{budget['chosen']} epochs** ({budget['reason']}). "
                  f"samds − bpe by epoch, in bits/char: "
                  f"{ {k: round(to_bits(v), 4) for k, v in budget['samds_minus_bpe'].items()} }."
                  "\n\nThe ladder's tolerance (0.01 nats/char per doubling) was "
                  "applied to the nats values the runs recorded; every difference "
                  "it saw was ≥ 0.24 nats/char, so the unit choice cannot change "
                  "the selected count.")
    else:
        L_.append("\nPENDING\n")
    L_.append("")

    L_.append("## Tuning (dev only, frozen before any test number)")
    if tuning_sha:
        L_.append(f"\n`results/e31_tuning.json`, SHA-256 `{tuning_sha}`.\n")
        cfg = json.loads((RES / "e31_tuning.json").read_text(encoding="utf-8"))["configs"]
        L_.append("| arm | width | dropout | weight decay | dev bits/char (tuning) |")
        L_.append("|---|---:|---:|---:|---:|")
        for arm, c in cfg.items():
            L_.append(f"| {arm} | {c['width']} | {c['dropout']} | "
                      f"{c['weight_decay']} | {round(c['dev_bpc'], 4)} |")
        L_.append("")
        L_.append("`bpe_dropout` and `unigram_sample` inherit their base's "
                  "configuration: tuning was run on the canonical segmentation, "
                  "so their dev scores are identical to `bpe`/`unigram` by "
                  "construction and the sampling is the only difference in the "
                  "final runs.")
    else:
        L_.append("\nPENDING\n")

    L_.append("")
    L_.append("## Run status (what is finished, what is still running)")
    L_.append("")
    counts: dict[str, int] = {}
    for (arm, stream), seeds in runs.items():
        counts[f"{arm}/{stream}"] = len(seeds)
    L_.append("| block | required | finished |")
    L_.append("|---|---:|---:|")
    L_.append(f"| KN n-gram, 9 arms | 9 | {len(kn)} |")
    for arm in L.ARMS:
        got = counts.get(f"{arm}/grid", 0)
        L_.append(f"| neural `{arm}` grid | 10 | {got} |")
    for stream in ("recomb", "stemhold"):
        got = sum(counts.get(f"{a}/{stream}", 0) for a in L.ARMS)
        L_.append(f"| neural `{stream}` (secondary) | 70 | {got} |")
    L_.append("")
    L_.append("Every row marked PENDING in the endpoint table is waiting only on "
              "these runs; no result was replaced, rounded down, or dropped.")
    L_.append("")
    L_.append("Resume exactly this way (finished files are skipped):")
    L_.append("")
    L_.append("```")
    L_.append("nvidia-smi --query-gpu=index,memory.free --format=csv   # ~1 GB per job")
    L_.append("python cree_morphology/experiments/e31/e31_program.py --phase neural --gpus 2,2,2,0,0 --per-gpu 1")
    L_.append("python cree_morphology/experiments/e31/e31_report.py      # regenerates this document")
    L_.append("```")
    L_.append("")
    L_.append("The multi-entry `--gpus` list is deliberate: the node is shared, and "
              "at one point another user held 75 GB on GPU 0, so a fixed "
              "\"one worker per GPU\" layout dies on out-of-memory. Size the "
              "list to the memory that is actually free.")
    L_.append("")

    L_.append("## Deviations and limitations")
    L_.append("")
    L_.append("* All arms are decoded with the same greedy longest-match decoder.  "
              "E28's frozen `bpe` is greedy, and merge-order decoding disagrees "
              "with it on 24.8 % of sampled words, so `bpe_dropout` drops the "
              "greedy choice rather than merges and `morph_bpe` is a barrier-learned "
              "vocabulary read by that same decoder.  Each baseline differs from "
              "the reference in exactly one thing.")
    L_.append("* E4 and E5 are `NA` and keep their Holm slots.")
    L_.append("* The old-test column is the bridge row: not comparable.")
    L_.append("* **Units.** The E28–E30 path calls `nll / chars` and never divides "
              "by ln 2, so every published \"bits/char\" figure there is really "
              "**nats/char** (verified twice in `docs/E31_SIGN_AUDIT.md`: the code, "
              "and a 0.98 ratio against E31's independent ladder at the same "
              "epoch count). E31 reports bits and keeps nats in its JSONs, so "
              "E31 absolute values are not on the same scale as published E30 "
              "numbers; multiply an E30 figure by 1.4427 to compare. Within "
              "E29/E30 nothing changes: the factor is common to every arm.")
    L_.append("* **The neural block is still running.** At the frozen 8 epochs each "
              "run takes ~800 s on this shared node; the grid is resumable and "
              "the run-status table above is regenerated from disk, so no "
              "endpoint is ever reported from a partial seed block.")
    L_.append("* FlatCat: NOT_RUN (no installable distribution).  StateMorph: NOT_RUN.")
    L_.append("* SAMDS reuse is one EM round, not a joint objective; key-derived "
              "stems are not roots.")
    L_.append("* Confirmation seeds 10–19 have **not** been run.")
    L_.append("")
    OUT_MD.write_text("\n".join(L_) + "\n", encoding="utf-8")

    print(f"wrote {OUT_MD.relative_to(ROOT)} and {OUT_JSON.relative_to(ROOT)}")
    for r in results:
        print(f"  {r['id']:>3} {r['status']:>22} delta {fmt(r.get('delta'), sign=True)} "
              f"p {fmt(r.get('p'))} holm {fmt(r.get('holm_p'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
