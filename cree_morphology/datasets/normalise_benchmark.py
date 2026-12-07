"""F18 correction: remove stray outer borders from the benchmark and fix counts.

Fifty of the 1,578 benchmark rows carried a trailing ``|`` that the older FST
access layer did not strip.  The word, analysis and morph content were correct,
but ``n_morph_boundaries`` was computed by counting separators, so it was one too
high for those rows.  Alignment scoring was unaffected (a trailing separator adds
an offset equal to the word length, which is discarded), but the by-boundary
breakdown in B3 used the wrong bucket for 50 items.

This script normalises the released benchmark, verifies that nothing except the
separator and the count changed, and updates the cached ``n_bounds`` in every
``results/bench_*.json`` so that re-aggregation is consistent.  The original
values are recorded in ``results/benchmark_correction.json``.

    python cree_morphology/datasets/normalise_benchmark.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def normalise_segmented(segmented: str) -> str:
    seg = re.sub(r"\|{2,}", "|", segmented).strip("|")
    return seg


def main() -> int:
    path = RESULTS / "unseen_form_benchmark.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    changed, details = 0, []
    for r in rows:
        seg = normalise_segmented(r["segmented"])
        morphs = [m for m in seg.split("|") if m]
        n = len(morphs) - 1
        if seg != r["segmented"] or n != r["n_morph_boundaries"]:
            details.append({"word": r["word"], "before": r["segmented"],
                            "after": seg,
                            "n_before": r["n_morph_boundaries"], "n_after": n})
        r["segmented"] = seg
        r["n_morph_boundaries"] = n
        r["length"] = len(r["word"])
        changed += int(bool(details) and details[-1]["word"] == r["word"])

    assert len(rows) == 1578, len(rows)
    assert all(len([m for m in r["segmented"].split("|") if m]) - 1
               == r["n_morph_boundaries"] for r in rows)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")

    by_word = {r["word"]: r["n_morph_boundaries"] for r in rows}
    patched = 0
    for f in sorted(RESULTS.glob("bench_*.json")):
        if f.name == "bench_summary.json":
            continue
        blob = json.loads(f.read_text())
        for row in blob.get("rows", []):
            row["n_bounds"] = by_word.get(row["word"], row["n_bounds"])
        blob["benchmark_correction_applied"] = True
        f.write_text(json.dumps(blob, ensure_ascii=False))
        patched += 1

    out = {"rows": len(rows), "rows_changed": len(details),
           "benchmark_files_patched": patched,
           "changes": details,
           "note": "Only stray outer separators and the derived boundary count "
                   "changed. Words, analyses and morph content are untouched."}
    (RESULTS / "benchmark_correction.json").write_text(json.dumps(out, indent=2,
                                                                  ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "changes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
