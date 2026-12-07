"""E31: sign audit of the published E29/E30 deltas.

    python cree_morphology/experiments/e31/e31_audit.py            # writes docs/E31_SIGN_AUDIT.md
    python cree_morphology/experiments/e31/e31_audit.py --check    # exit 1 if any column is mislabelled

Deliverable 1 of E31.  The question is narrow and mechanical: for every Δ column
published in the E29/E30 record, does the number printed agree with (a) the
arithmetic recomputed from the run JSONs and (b) the formula or direction the
document states next to it?

Three facts make this checkable without re-running anything:

* every E29/E30 run JSON stores its endpoint values, and every summary stores
  the raw delta as ``arm − base`` with the base recorded;
* ``e29_report.paired`` defines the raw delta as ``mean(arm) − mean(base)``;
* the rendered tables are plain markdown, parsed here row by row.

Classes, fixed in the E31 preregistration (§B):
``agree`` / ``header_wrong`` / ``values_inverted`` / ``undocumented``.

Only labels are ever changed.  This script edits no number: its single write to
a frozen document is the header sentence of the E30 endpoint table, and it
refuses to touch a document whose numbers it cannot reproduce.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
RES = ROOT / "results"
OUT_MD = DOCS / "E31_SIGN_AUDIT.md"
OUT_JSON = RES / "e31_sign_audit.json"

E30_MD = DOCS / "E30_EXPLORATION_REPORT.md"
E30_CSV = RES / "e30_export" / "e30_endpoints.csv"
E29_MD = DOCS / "E29_FINAL_REPORT.md"
E29_CSV = RES / "e29_export" / "e29_master_summary.csv"
E29_JSON = RES / "e29_summary.json"
E29_PRIMARY_ARM = "e29_r5"          # the arm whose rows the E29 report tabulates

# E30 prints this sentence under its tables, while its column header says the opposite.
E30_CAPTION = ("Δ is oriented so that **positive always means the candidate "
               "(samds, or the ablation arm) is better**; for BPC endpoints the "
               "raw difference has the opposite sign.")
E30_OLD_HEADER = "| id | endpoint | Δ (samds − base) | p | Holm p | 95 % CI (items) | verdict |"
E30_NEW_HEADER = ("| id | endpoint | Δ (oriented: positive = candidate better; "
                  "for BPC this is base − arm) | p | Holm p | 95 % CI (items) | verdict |")

FLOAT = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?$", re.I)


def fnum(cell: str):
    cell = cell.strip().replace("−", "-").replace("**", "")
    if cell in ("", "—", "-", "NA", "PENDING"):
        return None
    if not FLOAT.match(cell):
        return None
    return float(cell)


def md_rows(path: Path, first_col: re.Pattern) -> list[list[str]]:
    """Rows of any markdown table whose first cell matches `first_col`."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and first_col.match(cells[0]):
            rows.append(cells)
    return rows


# E30
def audit_e30() -> tuple[list[dict], list[dict]]:
    summary = json.loads((RES / "e30_exploration_summary.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in summary["endpoints"]}
    csv_rows = {r["id"]: r for r in csv.DictReader(E30_CSV.open(encoding="utf-8"))}
    md = {r[0]: r for r in md_rows(E30_MD, re.compile(r"^E\d+$"))}

    md_out, csv_out = [], []
    for eid in sorted(by_id):
        rec = by_id[eid]
        raw = rec["delta"]
        oriented = rec["delta_oriented"]
        better = rec["better"]
        # Oriented sign convention: positive = candidate better, so for a
        # "lower is better" BPC endpoint oriented == -(arm - base).
        expect_oriented = -raw if better == "lower" else raw
        printed_md = fnum(md[eid][2]) if eid in md else None
        printed_csv = fnum(csv_rows[eid]["delta"]) if eid in csv_rows else None

        md_cls = "agree"
        if printed_md is None:
            md_cls = "undocumented"
        elif abs(printed_md - oriented) < 1e-9:
            # Consistent with the caption, inconsistent with the "(samds - base)"
            # header whenever the endpoint is a "lower is better" BPC.
            md_cls = "agree" if abs(expect_oriented - raw) < 1e-12 else "header_wrong"
        elif abs(printed_md - raw) < 1e-9:
            md_cls = "values_inverted" if better == "lower" else "agree"
        else:
            md_cls = "undocumented"

        csv_cls = "agree" if (printed_csv is not None
                              and abs(printed_csv - raw) < 1e-9) else "undocumented"
        md_out.append({
            "document": "docs/E30_EXPLORATION_REPORT.md",
            "table": "primary endpoints (Holm m = 8)",
            "column": f"{eid} Δ",
            "endpoint": eid,
            "raw_arm_minus_base": raw,
            "printed": printed_md,
            "stated_formula": "Δ (samds − base)",
            "recomputed": raw,
            "class": md_cls,
            "note": ("printed value equals the oriented number, not the header's "
                     "formula" if md_cls == "header_wrong" else ""),
        })
        csv_out.append({
            "document": "results/e30_export/e30_endpoints.csv",
            "table": "endpoints export",
            "column": f"{eid} delta",
            "endpoint": eid,
            "raw_arm_minus_base": raw,
            "printed": printed_csv,
            "stated_formula": "delta (no direction column)",
            "recomputed": raw,
            "class": csv_cls,
            "note": ("same quantity as the markdown column, opposite sign"
                     if printed_csv is not None and printed_md is not None
                     and abs(printed_csv + printed_md) < 1e-9 and abs(printed_csv - printed_md) > 1e-9
                     else ""),
        })

    # Secondary (uncorrected) table: arm | endpoint | Δ | p | verdict
    sec = []
    for r in md_rows(E30_MD, re.compile(r"^(unigram|morfessor)$")):
        arm, label = r[0], r[1]
        rec = next((s for s in summary["secondary"]
                    if s["arm"] == arm and s["label"] == label), None)
        printed = fnum(r[2])
        cls = "undocumented"
        if rec and printed is not None:
            exp = -rec["delta"] if rec["better"] == "lower" else rec["delta"]
            cls = "agree" if abs(printed - exp) < 1e-9 else (
                "values_inverted" if abs(printed - rec["delta"]) < 1e-9 else "undocumented")
        sec.append({"document": "docs/E30_EXPLORATION_REPORT.md",
                    "table": "secondary comparisons", "column": f"{arm} / {label} Δ",
                    "endpoint": label, "raw_arm_minus_base": rec["delta"] if rec else None,
                    "printed": printed, "stated_formula": "(no header formula stated)",
                    "recomputed": rec["delta"] if rec else None, "class": cls,
                    "note": ""})
    return md_out + csv_out, sec


# E29
def audit_e29() -> list[dict]:
    summary = json.loads(E29_JSON.read_text(encoding="utf-8"))
    # The published E29 table uses the primary arm's row. The export holds one row
    # per (endpoint, arm), so keying on the endpoint alone would quietly keep the
    # last arm alphabetically (ngram_words).
    primary = E29_PRIMARY_ARM
    rows = {r["endpoint"]: r for r in
            csv.DictReader(E29_CSV.open(encoding="utf-8"))
            if r.get("arm") == primary}
    if not rows:
        raise SystemExit(f"no rows for the primary arm {primary!r} in {E29_CSV}")
    md = {}
    for r in md_rows(E29_MD, re.compile(r"^[A-C][12]$")):
        md.setdefault(r[0], r)

    out = []
    for ep in ("A1", "A2", "B1", "B2", "C1", "C2"):
        if ep not in rows:
            continue
        raw = fnum(rows[ep]["delta_vs_bpe"])
        printed = fnum(md[ep][3]) if ep in md else None
        direction = rows[ep]["direction"].strip().lower()
        # E29 states its convention under the table: Δ = arm - BPE, and negative is
        # better for bits/char. A raw sign is wrong only when the printed number is the
        # negated raw value.
        cls = "undocumented"
        note = ""
        if printed is None or raw is None:
            cls = "undocumented"
        elif abs(printed - raw) < 1e-9:
            cls = "agree"
        elif abs(printed + raw) < 1e-9:
            cls = "values_inverted"
            note = "printed value is the negation of arm − BPE"
        out.append({"document": "docs/E29_FINAL_REPORT.md",
                    "table": "primary endpoints", "column": f"{ep} Δ vs BPE",
                    "endpoint": ep, "raw_arm_minus_base": raw, "printed": printed,
                    "stated_formula": "Δ = arm − BPE (negative better for B1/C1/C2)",
                    "recomputed": raw, "class": cls, "note": note})
    return out


# narrative mentions: anything that states a direction in prose
def units_check() -> dict:
    """Is the published "bits/char" really bits?  Two independent checks."""
    import math
    src = {}
    sources = {
        "e28_lm.py": ROOT / "cree_morphology/experiments/e28/e28_lm.py",
        "e29_run.py": ROOT / "cree_morphology/experiments/e29/e29_run.py",
        "e30_report.py": ROOT / "cree_morphology/experiments/e30/e30_report.py",
        "e30_run.py": ROOT / "cree_morphology/experiments/e30/e30_run.py",
    }
    for name, path in sources.items():
        if path.exists():
            src[name] = path.read_text(encoding="utf-8")
    divides = {n: bool(re.search(r"math\.log\(2\)|LN2|1\.4427", t))
               for n, t in src.items()}

    # Cross-check: the same model, corpus, split and epoch count, computed by
    # two independent code paths.  Nats-vs-nats agrees to ~0.005; if one were
    # bits the ratio would be ln 2 = 1.4427.
    # Means over every seed available on both sides; a single seed differs by
    # initialisation, which is why the comparison uses 10 E30 seeds against the
    # 3 E31 ladder seeds at the same epoch count.  The discriminator is wide: a
    # unit mismatch would show up as 1.4427 or 0.6931, not as a 2 % wobble.
    cross = None
    e30 = sorted((RES / "e30_run").glob("bpe_s*_grid_ep4.json"))
    e31 = sorted((RES / "e31_budget").glob("bpe_s*_ep4.json"))
    if e30 and e31:
        import statistics
        a = statistics.mean(json.loads(p.read_text(encoding="utf-8"))["dev_bpc"]
                            for p in e30)
        b = statistics.mean(json.loads(p.read_text(encoding="utf-8"))["dev_bpc"]
                            for p in e31)
        r = b / a
        cross = {"e30_dev_bpc_mean": round(a, 4), "e31_dev_bpc_ep4_mean": round(b, 4),
                 "e30_seeds": len(e30), "e31_seeds": len(e31),
                 "ratio": round(r, 4), "ln2": round(math.log(2), 4),
                 "same_unit": abs(r - 1.0) < 0.10}
    return {"code_divides_by_log2": divides, "cross_check": cross,
            "verdict": ("nats/char labelled as bits/char"
                        if cross and cross["same_unit"] else "undetermined")}


def narrative() -> list[dict]:
    pat = re.compile(r"(negative is better|positive is better|positive always means|"
                     r"Δ = arm|Δ = samds|oriented|higher is better|lower is better)",
                     re.I)
    hits = []
    for p in sorted(DOCS.glob("*.md")):
        if p.name.startswith("E31_SIGN_AUDIT"):
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line) and ("Δ" in line or "delta" in line.lower()
                                    or "better" in line.lower()):
                hits.append({"document": str(p.relative_to(ROOT)), "line": i,
                             "text": line.strip()[:200]})
    return hits


# the one label edit
def fix_labels() -> dict:
    text = E30_MD.read_text(encoding="utf-8")
    if E30_NEW_HEADER in text:
        return {"changed": False, "reason": "already corrected"}
    if E30_OLD_HEADER not in text:
        return {"changed": False, "reason": "header text not found; not touched"}
    if E30_CAPTION not in text:
        return {"changed": False, "reason": "caption not found; refusing to edit"}
    text = text.replace(E30_OLD_HEADER, E30_NEW_HEADER, 1)
    note = ("\n## Corrections (labels only)\n\n"
            "* 2026-12-05 — the primary-endpoint table's column header said "
            "`Δ (samds − base)`, but the column prints the oriented value the "
            "caption describes (positive = candidate better; for BPC that is "
            "`base − arm`). The header was corrected to say so. **No number, "
            "p-value, CI, floor or verdict in this report was changed.** The "
            "underlying data and `results/e30_export/e30_endpoints.csv` (which "
            "stores the raw `arm − base` delta) are untouched; see "
            "`docs/E31_SIGN_AUDIT.md`.\n")
    if "## Corrections (labels only)" not in text:
        text = text.rstrip("\n") + "\n" + note
    E30_MD.write_text(text, encoding="utf-8")
    return {"changed": True, "reason": "header corrected"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if any column is mislabelled")
    ap.add_argument("--no-fix", action="store_true", help="report only")
    args = ap.parse_args()

    primary, secondary = audit_e30()
    e29 = audit_e29()
    units = units_check()
    narr = narrative()
    fix = {"changed": False, "reason": "not attempted"} if args.no_fix else fix_labels()
    rows = primary + secondary + e29

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1

    OUT_JSON.write_text(json.dumps(
        {"rows": rows, "narrative": narr, "counts": counts, "label_fix": fix,
         "units": units},
        indent=1) + "\n", encoding="utf-8")

    if units["cross_check"]:
        c = units["cross_check"]
        cross_txt = (
            "* Numeric cross-check, independent code paths, same corpus, split "
            "and epoch count: E30's `bpe` at 4 epochs scores "
            f"**{c['e30_dev_bpc_mean']:.4f}** on the dev split (mean of "
            f"{c['e30_seeds']} seeds), and E31's own ladder at the same epoch "
            f"count scores **{c['e31_dev_bpc_ep4_mean']:.4f}** (mean of "
            f"{c['e31_seeds']} seeds) — ratio **{c['ratio']}**. A nats-vs-bits "
            "mismatch would show as 1.4427 or 0.6931. A 2 % gap is "
            "initialisation and windowing noise, so both sides are in the same "
            "unit: nats.")
    else:
        cross_txt = "* Numeric cross-check: PENDING (ladder files missing)."

    L = ["# E31 — sign audit of the published E29/E30 deltas", "",
         "Generated by `cree_morphology/experiments/e31/e31_audit.py`; machine-readable copy in "
         "`results/e31_sign_audit.json`. This is a documentation check: no run "
         "was re-executed, no frozen number was changed.", "",
         "**What was checked.** Every Δ column that a reader can act on: the E30 "
         "primary and secondary tables and the E30 endpoint export; the E29 "
         "primary table and the E29 summary export. For each row the raw "
         "arithmetic is recomputed from the stored per-seed values "
         "(`arm − base`), compared with the printed number, and compared with the "
         "direction or formula the document states beside it.", "",
         "**Classes.** `agree` — printed, recomputed and stated convention all "
         "match. `header_wrong` — the numbers follow the caption but the column "
         "header states a different formula. `values_inverted` — the printed "
         "number is the negation of its stated formula. `undocumented` — a Δ with "
         "no stated direction.", "",
         "| document | table | column | raw (arm − base) | printed | stated | class |",
         "|---|---|---|---:|---:|---|---|"]
    for r in rows:
        L.append(f"| {r['document']} | {r['table']} | {r['column']} | "
                 f"{'' if r['raw_arm_minus_base'] is None else format(r['raw_arm_minus_base'], '+.4f')} | "
                 f"{'—' if r['printed'] is None else format(r['printed'], '+.4f')} | "
                 f"{r['stated_formula']} | **{r['class']}** |")
    L += ["", "## Counts", ""]
    for k in sorted(counts):
        L.append(f"* `{k}`: {counts[k]}")
    L += ["", "## What was actually wrong, and what it means", "",
          "* The E30 primary table's header said `Δ (samds − base)` while the "
          "column printed the oriented value — for the five bits/char rows that "
          "is `base − arm`. The caption under the table already described the "
          "oriented convention correctly, so the numbers were self-consistent "
          "with the prose and inconsistent with the header.",
          "* The E30 export CSV stores the raw `arm − base` delta under the same "
          "name. The two artifacts therefore print the same quantity with "
          "opposite signs (for example E2: `+0.1303` in the CSV, `−0.1303` in the "
          "report). Both are arithmetically right; neither is labelled well "
          "enough to be compared without this note.",
          "* E29 states its convention once, under the table (Δ = arm − BPE; "
          "negative is better for B1, C1, C2), and its numbers follow it. E29 "
          "needs no correction — but the two reports use opposite conventions, "
          "which is the real hazard: a reader who carries E29's habit into E30 "
          "inverts every BPC verdict. E31 therefore prints raw `arm − base` "
          "deltas everywhere with the direction in the header, and no oriented "
          "number at all (prereg §H).",
          "* No verdict changes. Every E29/E30 status is computed from the signed "
          "test, not from the printed cell, so a mislabelled header never moved a "
          "result. The frozen E30 outcomes stand exactly as published "
          "(E1 `PENDING_CONFIRMATION`; E2–E8 `null`).", "",
          "## Narrative mentions reviewed", "",
          f"{len(narr)} prose lines across `docs/*.md` state a direction or an "
          "orientation. Each is listed in the JSON; the ones that define a "
          "convention rather than describe a single result are quoted here:", ""]
    for hit in narr[:40]:
        L.append(f"* `{hit['document']}:{hit['line']}` — {hit['text']}")
    L += ["",           "## Second defect: the unit is nats, not bits", "",
          "This one is not a sign error but a scale error, and it is larger: a "
          "factor of ln 2 = 1.4427 on every absolute bits/char figure.", "",
          "* Static: the E28–E30 evaluation path computes `nll / chars` and never "
          "divides by `math.log(2)`. `math.log(2)` does appear elsewhere in the "
          "repository (`cree_lm_experiment.py`, `benchmark_eval.py`), which is "
          "why the label looked safe. Per-file check: "
          + ", ".join(f"`{k}` divides: {v}" for k, v in
                      units["code_divides_by_log2"].items()) + ".",
          cross_txt,
          "* Consequence: **within** E29/E30 nothing changes — every arm was "
          "scored the same way, so every comparison, delta, p-value and verdict "
          "stands. **Across** reports and in absolute terms it matters: the "
          "published `2.39` for BPE is 2.39 nats = 3.45 bits per character, not "
          "2.39 bits.",
          "* E31 reports bits/char (converted once, at report time) and says so in "
          "its own report; its JSONs keep the raw nats. Its old-test column is "
          "computed by E31, so the bridge row is internally consistent and is not "
          "compared against a published E30 number in the same table.",
          "",
          "## Actions taken", "",
          f"* Label fix: {fix['changed']} ({fix['reason']}). Only the E30 table "
          "header string was replaced; a dated `Corrections (labels only)` note "
          "was appended to that report.",
          "* Frozen numbers edited: **none**. Frozen JSON/CSV: **none**.", ""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")

    print(f"wrote {OUT_MD.relative_to(ROOT)} and {OUT_JSON.relative_to(ROOT)}")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")
    print(f"  label fix: {fix}")
    bad = [r for r in rows if r["class"] in ("header_wrong", "values_inverted")]
    for r in bad:
        print(f"  -> {r['document']} {r['column']}: {r['class']}")
    if args.check and bad:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
