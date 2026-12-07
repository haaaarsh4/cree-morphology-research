"""Fail if the record contradicts the repaired evaluation.

    python cree_morphology/checks/check_record_consistency.py

Checks:
  1. no number from `cree_morphology/checks/withdrawn_numbers.json` appears outside the
     "## Corrections log (withdrawn results)" section;
  2. the key table in section 6.2 only contains numbers present in
     `results/e31_key_eval.json`;
  3. the title's experiment range matches the highest recorded experiment and
     includes E32 when E32 artefacts exist;
  4. the corrections-log heading exists exactly once.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "docs" / "RESEARCH_COMPLETE_RECORD.md"
E31_JSON = ROOT / "results" / "e31_key_eval.json"
WITHDRAWN = ROOT / "cree_morphology" / "checks" / "withdrawn_numbers.json"
LOG_HEADING = "## Corrections log (withdrawn results)"
NUM = re.compile(r"-?\d+\.\d+")


def numbers(obj, out: list[float]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            numbers(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.append(float(obj))


def main() -> int:
    text = RECORD.read_text(encoding="utf-8")
    failures = []

    if text.count(LOG_HEADING) != 1:
        failures.append(f"corrections-log heading appears {text.count(LOG_HEADING)} times")
    before, _, after = text.partition(LOG_HEADING)

    reg = json.loads(WITHDRAWN.read_text())
    for entry in reg["withdrawn"]:
        token = entry["number"]
        pat = re.compile(r"(?<![\d.])" + re.escape(token) + r"(?![\d])")
        hits = list(pat.finditer(before))
        if hits:
            i = hits[0].start()
            failures.append(
                f"{entry['experiment']} withdrawn {token} still outside the log: "
                f"...{before[max(0, i - 45):i + len(token) + 25]!r}...")

    # Key table numbers must exist in the harness JSON.
    pool: list[float] = []
    numbers(json.loads(E31_JSON.read_text()), pool)
    i = before.find("| instrument / arm |")
    j = before.find("### 6.3", i)
    if i < 0 or j < 0:
        failures.append("section 6.2 key table not found")
    else:
        for tok in NUM.findall(before[i:j]):
            v = float(tok)
            places = len(tok.split(".")[1])
            tol = 0.5 * 10 ** (-places) + 1e-9
            if not any(abs(x - v) <= tol for x in pool):
                failures.append(f"section 6.2 number {tok} absent from "
                                f"{E31_JSON.name}")

    # Title range vs highest recorded experiment.
    m = re.search(r"\((E0[–-]E(\d+))\)", text[:400])
    highest = max(int(x) for x in re.findall(r"^### E(\d+)", text, re.M))
    if not m:
        failures.append("title range not found in the first 400 characters")
    else:
        title_top = int(m.group(2))
        if title_top != highest:
            failures.append(f"title says E0-E{title_top}, highest recorded is E{highest}")
        if highest >= 32 and "E32" not in m.group(1):
            failures.append("E32 artefacts exist but the title stops at E31")
    if (ROOT / "results" / "e32_exploration_summary.json").exists() \
            and "E32" not in text[:400]:
        failures.append("E32 summary exists but the title/scope do not mention E32")

    print(f"withdrawn numbers checked: {len(reg['withdrawn'])}")
    print(f"section 6.2 numbers checked: {len(NUM.findall(before[i:j])) if i >= 0 else 0}")
    print(f"highest recorded experiment: E{highest}; title: {m.group(1) if m else '—'}")
    if failures:
        print("\nFAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("\nOK: the record contains no withdrawn number outside the log, "
          "and agrees with the key harness and the experiment range")
    return 0


if __name__ == "__main__":
    sys.exit(main())
