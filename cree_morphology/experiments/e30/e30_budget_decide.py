"""Apply the preregistered budget rule to the dev-only check and fill the prereg.

    python cree_morphology/experiments/e30/e30_budget_decide.py            # report only
    python cree_morphology/experiments/e30/e30_budget_decide.py --write    # fill PREREGISTRATION_E30.md

Rule (frozen in the prereg before any E30 result):

    Choose the smallest E in {1, 2, 4} such that both arms' dev bits/char change
    by less than 0.01 nats/char between E and the next doubling (seed means over
    seeds 0-2, dev carve-out only).  If neither 2 nor 4 satisfies it, use 4.

It also reports the exploratory dev analogue of the E29 C1 gap,
``e29_r5 - bpe`` at each epoch count, which is the question the user asked:
does the gap shrink with more training?
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUDGET = ROOT / "results" / "e30_budget"
OUT = ROOT / "results" / "e30_budget_decision.json"
PREREG = ROOT / "docs" / "PREREGISTRATION_E30.md"
TOL = 0.01
EPOCHS = (1, 2, 4)


def seed_means() -> dict[tuple[str, int], dict]:
    rows: dict[tuple[str, int], list[dict]] = {}
    for p in sorted(BUDGET.glob("*.json")):
        if p.name == "status.json":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.setdefault((d["arm"], d["epochs"]), []).append(d)
    out = {}
    for k, ds in rows.items():
        vals = [d["dev_bpc"] for d in ds]
        out[k] = {"n": len(vals), "mean": round(statistics.mean(vals), 4),
                  "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else None,
                  "seeds": sorted(d["seed"] for d in ds)}
    return out


def decide(means: dict) -> dict:
    missing = [(a, e) for a in ("bpe", "e29_r5") for e in EPOCHS
               if (a, e) not in means]
    if missing:
        return {"status": "PENDING", "missing": missing}
    gaps = {}
    for e in EPOCHS:
        gaps[e] = round(means[("e29_r5", e)]["mean"] - means[("bpe", e)]["mean"], 4)
    stable = {}
    for e in (1, 2):
        stable[e] = all(abs(means[(a, e)]["mean"] - means[(a, 2 * e)]["mean"]) < TOL
                        for a in ("bpe", "e29_r5"))
    chosen = 1 if stable[1] else 2 if stable[2] else 4
    return {"status": "done", "chosen_epochs": chosen,
            "stable_at": {str(k): v for k, v in stable.items()},
            "gap_dev_bpc": {str(k): v for k, v in gaps.items()},
            "rule": "smallest E in {1,2,4} with |BPC(E)-BPC(2E)| < 0.01 for both "
                    "arms, else 4; dev carve-out, seeds 0-2",
            "tolerance": TOL}


def table(means, decision) -> str:
    lines = ["| arm | epochs | seeds | dev bits/char | between-seed SD |",
             "|---|---:|---:|---:|---:|"]
    for (arm, e) in sorted(means, key=lambda k: (k[0], k[1])):
        m = means[(arm, e)]
        lines.append(f"| {arm} | {e} | {m['n']} | {m['mean']:.4f} | "
                     f"{m['sd'] if m['sd'] is not None else '—'} |")
    lines.append("")
    if decision["status"] == "done":
        g = decision["gap_dev_bpc"]
        lines.append(f"Dev gap `e29_r5 − bpe`: 1 epoch {g['1']:+.4f}, "
                     f"2 epochs {g['2']:+.4f}, 4 epochs {g['4']:+.4f} nats/char. "
                     f"Stable at 1 epoch: {decision['stable_at']['1']}; at 2 "
                     f"epochs: {decision['stable_at']['2']}. "
                     f"**Chosen budget: {decision['chosen_epochs']} epochs.**")
    else:
        lines.append(f"PENDING — missing {decision['missing']}.")
    return "\n".join(lines)


def write_prereg(decision: dict, text: str) -> None:
    if decision["status"] != "done":
        raise SystemExit("cannot freeze a budget while the check is incomplete")
    doc = PREREG.read_text(encoding="utf-8")
    doc = doc.replace("**Frozen budget:** PENDING_DEV_CHECK epochs",
                      f"**Frozen budget:** {decision['chosen_epochs']} epochs")
    doc = doc.replace("<!-- DEV_TABLE -->", text)
    doc = doc.replace("**Status: NOT YET FROZEN.**",
                      "**Status: FROZEN** (committed before any E30 exploration run).")
    doc = doc.replace(
        "The budget line below is `PENDING_DEV_CHECK` until\nthe exploratory dev "
        "check in §D finishes; the runner refuses to start without a\nnumeric "
        "budget, and this file is committed (frozen) before any E30 exploration\n"
        "result exists.",
        "The budget below was chosen mechanically from the exploratory dev check\n"
        "in §D and this file was committed before any E30 exploration result\nexisted.")
    PREREG.write_text(doc, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    means = seed_means()
    decision = decide(means)
    payload = {"decision": decision, "means": {f"{a}|{e}": v
                                               for (a, e), v in means.items()},
               "text": table(means, decision)}
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(table(means, decision))
    print(f"-> {OUT.relative_to(ROOT)}")
    if args.write:
        write_prereg(decision, payload["text"])
        print(f"prereg frozen at {decision['chosen_epochs']} epochs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
