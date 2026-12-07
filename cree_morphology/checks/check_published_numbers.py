"""Fail if a published number is absent from the results it claims to come from.

    python cree_morphology/checks/check_published_numbers.py

Checked:
  * the key table in `docs/E31_EXPLORATION_REPORT.md` (between the KEY_TABLE
    markers) against `results/e31_key_eval.json`;
  * E32's primary-endpoint and per-arm tables in
    `docs/E32_EXPLORATION_REPORT.md` against
    `results/e32_exploration_summary.json`;
  * the visible text of every `website/*.html` page against the whole results
    set: the three summaries, the key harness, the tuning table, the corpus
    stats, and every run JSON under `results/e31_run/` and `results/e32_run/`;
  * every number stored in the figure payload
    `website/assets/data/figures.json`, which is what the pages draw.

Two rules keep the page check honest rather than noisy:
  * tags are stripped before numbers are read, so chart coordinates, inline
    styles and DOI links are not mistaken for claims;
  * a number must round to a value that exists at the same printed precision.

Integer counts are not checked here: they are structural (documents, seeds,
runs) and are derived from the same files by `website/build_data.py`.

Exit status 1 on any miss.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
WEB = ROOT / "website"
RES = ROOT / "results"

E31_REPORT = DOCS / "E31_EXPLORATION_REPORT.md"
E32_REPORT = DOCS / "E32_EXPLORATION_REPORT.md"

E31_KEY = RES / "e31_key_eval.json"
E31_SUM = RES / "e31_exploration_summary.json"
E32_SUM = RES / "e32_exploration_summary.json"
EXTRA = [RES / "e31_tuning.json", RES / "verified_corpus_stats.json"]
RUN_DIRS = [RES / "e31_run", RES / "e32_run"]
FIGURES = WEB / "assets" / "data" / "figures.json"

# A claim is a number that stands on its own. Licence identifiers such as
# "AGPL-3.0" and versioned file names are not claims, so a number glued to a
# word or to a hyphenated word is skipped.
NUM = re.compile(r"(?<![\w.-])-?\d+\.\d+")
BLOCK = re.compile(r"<(svg|script|style)\b.*?</\1>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")


def numbers(obj, out: list[float]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            numbers(v, out)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, int):
        return  # counts are structural, see the module docstring
    elif isinstance(obj, float):
        out.append(obj)


def known(paths) -> list[float]:
    out: list[float] = []
    for p in paths:
        numbers(json.loads(p.read_text(encoding="utf-8")), out)
    return out


def missing(text: str, pool: list[float]) -> list[str]:
    bad = []
    for tok in NUM.findall(text):
        v = float(tok)
        places = len(tok.split(".")[1])
        tol = 0.5 * 10 ** (-places) + 1e-9
        if not any(abs(x - v) <= tol for x in pool):
            bad.append(tok)
    return bad


def region(text: str, start: str, end: str) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i + len(start))
    return text[i:j if j > 0 else len(text)]


def visible(html: str) -> str:
    """Page text with charts, scripts and every tag removed."""
    return TAG.sub(" ", BLOCK.sub(" ", html))


def main() -> int:
    failures = []
    key_pool = known([E31_KEY])
    e32_pool = known([E32_SUM])
    run_files = [p for d in RUN_DIRS if d.is_dir() for p in sorted(d.glob("*.json"))]
    page_pool = known([E31_KEY, E31_SUM, E32_SUM, *EXTRA, *run_files])

    e31_text = E31_REPORT.read_text(encoding="utf-8")
    e31_block = region(e31_text, "<!-- KEY_TABLE:START -->", "<!-- KEY_TABLE:END -->")
    if not e31_block:
        failures.append(f"{E31_REPORT.name}: key-table markers not found")
    else:
        bad = missing(e31_block, key_pool)
        if bad:
            failures.append(f"{E31_REPORT.name} key table: {sorted(set(bad))}")

    e32_text = E32_REPORT.read_text(encoding="utf-8")
    for start, end in (("## Primary endpoints", "## Verdicts"),
                       ("## Per-arm summary", "## Run status")):
        block = region(e32_text, start, end)
        if not block:
            failures.append(f"{E32_REPORT.name}: section {start!r} not found")
            continue
        bad = missing(block, e32_pool)
        if bad:
            failures.append(f"{E32_REPORT.name} {start}: {sorted(set(bad))}")

    pages = sorted(WEB.glob("*.html")) if WEB.is_dir() else []
    if not pages:
        failures.append("website pages: none found")
    for page in pages:
        bad = missing(visible(page.read_text(encoding="utf-8")), page_pool)
        if bad:
            failures.append(f"{page.name}: {sorted(set(bad))}")

    fig_count = 0
    if FIGURES.exists():
        payload = json.loads(FIGURES.read_text(encoding="utf-8"))
        study = payload.get("study", {})
        drawn: list[float] = []
        numbers(study, drawn)
        fig_count = len(drawn)
        bad = []
        for v in drawn:
            if not any(abs(x - v) <= 1e-9 for x in page_pool):
                bad.append(v)
        if bad:
            failures.append(f"figures.json study block: {sorted(set(round(b, 4) for b in bad))}")
    else:
        failures.append("figures.json: not found (run website/build_data.py)")

    print(f"E31 key-table numbers checked against {E31_KEY.name}: "
          f"{len(NUM.findall(e31_block)) if e31_block else 0} tokens")
    print(f"E32 table numbers checked against {E32_SUM.name}")
    print(f"run files pooled: {len(run_files)}")
    print(f"website pages checked: {len(pages)}")
    print(f"figure values checked against the results set: {fig_count}")
    if failures:
        print("\nFAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("\nOK: every checked number exists in its results file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
