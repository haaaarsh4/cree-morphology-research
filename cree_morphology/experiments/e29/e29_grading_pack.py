"""E29: build Archer's blinded grading sheet.  It prepares; it never grades.

    python cree_morphology/experiments/e29/e29_grading_pack.py --words 40
    python cree_morphology/experiments/e29/e29_grading_pack.py --words 20 --out results/e29_grading_small

The **sources are fixed before grading starts** and are not chosen after seeing
anything: three systems (`e29_r5`, `bpe`, `morfessor`) plus two controls
(`human_key`, the key's own segmentation, and `random`, a matched-rate random
cut).  `human_key` is a *control*, not a system: it prices how well the sheet and
rubric agree with the sheet's own authority.  Providing it to a grader who does
not see the key is not self-grading, and no automatic score of Archer's grades is
computed here.

Every proposal is shuffled per word and re-labelled (`A`, `B`, …), so a grader
cannot track one system across rows.  The mapping is written to a separate file
that must not travel with the sheet.

Outputs (under `results/e29_grading/`, which is git-ignored: the split sheet is
**not released** pending the OCAP/CARE decision with Archer):

* ``grading_sheet.csv``  one row per (word, proposal), grade columns blank
* ``blinding_key.csv``   item_id → source, kept apart from the sheet
* ``manifest.json``      counts, sampling seed, sources, git commit, date
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_run as R  # noqa: E402
import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402

SOURCES = ("e29_r5", "bpe", "morfessor", "human_key", "random")
SAMPLE_SEED = 29
RUBRIC = ("0 = no morphological structure / wrong; 1 = one boundary roughly "
          "right; 2 = mostly right, one error; 3 = correct; ? = cannot judge")


def key_rows() -> dict[str, str]:
    out = {}
    for r in S.load_key():
        out.setdefault(r["word"], r["split"])
    return out


def system_segments(seg_path: Path) -> dict[str, list[str]]:
    data = json.loads(seg_path.read_text(encoding="utf-8"))
    return {w: [p.lstrip("▁") for p in ps if p.lstrip("▁")]
            for w, ps in data["segments"].items()}


def random_segment(word: str, n_chunks: int, rng: random.Random) -> list[str]:
    """Matched-rate random cut: same number of pieces as the key's reading."""
    if n_chunks <= 1 or len(word) < 2:
        return [word]
    cuts = sorted(rng.sample(range(1, len(word)), min(n_chunks - 1, len(word) - 1)))
    parts, prev = [], 0
    for c in cuts:
        parts.append(word[prev:c])
        prev = c
    parts.append(word[prev:])
    return parts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=40,
                    help="how many words Archer has capacity to grade")
    ap.add_argument("--out", default=str(ROOT / "results" / "e29_grading"))
    ap.add_argument("--seg", default=str(ROOT / "results" / "e29_seg"
                                         / "e29_r5_s0_grid.json"))
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    seg_path = Path(args.seg)
    if not seg_path.exists():
        raise SystemExit(f"missing {seg_path}: run e29_run.py --arm e29_r5 --seg-out first")

    key = key_rows()
    bpe = R.PieceTok("bpe")
    morf = R.PieceTok("morfessor")
    e29 = system_segments(seg_path)

    # Sample words that every source can segment, deterministically.
    pool = sorted(w for w in key if w in e29 and len(w) > 3)
    words = sorted(random.Random(SAMPLE_SEED).sample(pool, min(args.words, len(pool))))

    proposals = []
    for w in words:
        gold = [p for p in key[w].split("|") if p]
        srcs = {
            "e29_r5": e29.get(w),
            "bpe": bpe.pieces(w),
            "morfessor": morf.pieces(w),
            "human_key": gold,
            "random": random_segment(w, len(gold), random.Random(zlib.crc32(w.encode()))),
        }
        for source in SOURCES:
            parts = [p for p in (srcs[source] or []) if p]
            if "".join(parts) != w:          # Never show a proposal that loses text.
                continue
            proposals.append({"word": w, "source": source, "proposal": " - ".join(parts)})

    order = list(proposals)
    random.Random(SAMPLE_SEED).shuffle(order)
    sheet, blind = [], []
    for i, item in enumerate(order, 1):
        item_id = f"i{i:04d}"
        sheet.append({"item_id": item_id, "word": item["word"],
                      "proposal": item["proposal"], "grade_0_3": "",
                      "confidence": "", "notes": ""})
        blind.append({"item_id": item_id, "word": item["word"],
                      "source": item["source"]})

    write_csv(outdir / "grading_sheet.csv", sheet)
    write_csv(outdir / "blind_key.csv", blind)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         text=True).strip()
    except Exception:                                    # noqa: BLE001
        commit = "unknown"
    manifest = {"words": len(words), "items": len(sheet), "sources": list(SOURCES),
                "sample_seed": SAMPLE_SEED, "rubric": RUBRIC,
                "regrade_fraction": 0.10, "commit": commit,
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "graded": False,
                "note": "prepared only; no grades exist and nothing is released"}
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n",
                                         encoding="utf-8")
    print(json.dumps(manifest, indent=1))
    print(f"wrote {outdir}/grading_sheet.csv, blind_key.csv, manifest.json")
    return 0


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
