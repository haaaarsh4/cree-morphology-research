"""Draw a random sample of the newly added key rows, with the printed text.

    python cree_morphology/checks/check_new_rows.py [n] [seed]

The sample is for reading by eye: it prints the row (word, split, gloss,
source, page) next to the source line it was taken from, so a wrong letter or
a misplaced boundary is visible without opening the book.  The page text is
the checked transcription for Meet Cree and the Oxford chapter (their PDFs are
either OCR-damaged or interlinear); for the other sources it is the printed
line in `data/human_key/text/`.

Output: `results/human_key_new_rows_check.json` plus a markdown table on
stdout.
"""
from __future__ import annotations

import collections
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY = ROOT / "data" / "human_key" / "cree_splits.csv"
TEXT = ROOT / "data" / "human_key" / "text"
OUT = ROOT / "results" / "human_key_new_rows_check.json"
NEW_SOURCES = {"MEETCREE1981", "OXFORD2019"}


def page_text_index() -> dict[tuple[str, str], str]:
    """(source, word as printed) -> the source's own line, from the TSVs."""
    index: dict[tuple[str, str], str] = {}
    for name, source in (("meetcree_checked.tsv", "MEETCREE1981"),
                         ("oxford_checked.tsv", "OXFORD2019")):
        path = TEXT / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 4:
                continue
            printed = fields[1].strip()
            index[(source, "".join(printed.split("-")).lower())] = (
                f"{fields[4]}  [p.{fields[0]}]" if len(fields) > 4 else f"p.{fields[0]}")
    return index


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    rows = [r for r in csv.DictReader(KEY.open(encoding="utf-8"))
            if set(r["source_id"].split(";")) & NEW_SOURCES]
    index = page_text_index()
    rng = random.Random(seed)
    sample = rng.sample(sorted(rows, key=lambda r: (r["word"], r["split"])),
                        min(n, len(rows)))

    out = []
    for row in sample:
        sources = [s for s in row["source_id"].split(";") if s in NEW_SOURCES]
        source = sources[0]
        text = index.get((source, row["word"]), "")
        if not text:
            text = index.get((source, row["orig_form"].lower()), "")
        out.append({
            "word": row["word"], "split": row["split"],
            "gloss": row["gloss"], "dialect": row["dialect"],
            "source_id": source, "page_or_table": row["page_or_table"],
            "page_text": text,
            "concatenates": "".join(row["split"].split("|")) == row["word"],
        })

    # every row of the sample must pass the check it is being spot-checked for
    broken = [o for o in out if not o["concatenates"]]
    if broken:
        raise SystemExit(f"sampled rows that do not concatenate: {broken}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seed": seed, "requested": n,
                               "new_rows_in_key": len(rows),
                               "by_source": dict(collections.Counter(
                                   s for r in rows
                                   for s in r["source_id"].split(";")
                                   if s in NEW_SOURCES)),
                               "sample": out},
                              indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")

    print(f"{len(rows)} new rows in the key; sample of {len(out)} (seed {seed})\n")
    print("| # | word | split | gloss | source, page | printed text |")
    print("| --- | --- | --- | --- | --- | --- |")
    for i, o in enumerate(out, 1):
        print(f"| {i} | {o['word']} | {o['split']} | {o['gloss']} | "
              f"{o['source_id']} {o['page_or_table']} | "
              f"{o['page_text'].replace('|', '/')} |")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
