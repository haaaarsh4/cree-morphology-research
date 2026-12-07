"""E28 A3: export 20 random Meet Cree rows as image crops with the key row.

Each output image has a header (row id, word, split, book page) and the page
region around the printed form.  PDF page = book page + 18.

    python cree_morphology/experiments/e28/e28_a3_meetcree_crops.py
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
PDF = ROOT / "data/human_key/raw/meetcree1981.pdf"
TSV = ROOT / "data/human_key/audit/meetcree_image.tsv"
KEY = ROOT / "data/human_key/cree_splits_v2.csv"
OUT = ROOT / "results" / "e28_meetcree_crops"
SEED = 11
N = 20
ZOOM = 150 / 72


def plain(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tsv = {}
    for line in TSV.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        page, word, affixes, gloss, note = (line.split("\t") + [""] * 5)[:5]
        tsv.setdefault(word, []).append(
            {"page": int(page), "affixes": affixes, "gloss": gloss, "note": note})

    rows = [r for r in csv.DictReader(KEY.open(encoding="utf-8"))
            if "MEETCREE1981" in r["source_id"] and r["word"] in tsv]
    rows = sorted(rows, key=lambda r: r["row_id"])
    pick = random.Random(SEED).sample(rows, min(N, len(rows)))

    doc = pymupdf.open(PDF)
    manifest = []
    for row in pick:
        word, split = row["word"], row["split"]
        pages = sorted({t["page"] for t in tsv[word]})
        book_page = pages[0]
        page = doc[book_page + 17]
        # The PDF is a scan with no text layer; export the whole page so the
        # table/text region can be checked by eye.
        hits = []
        pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM),
                              clip=pymupdf.Rect(30, 30, page.rect.width - 30,
                                                page.rect.height - 30))
        crop = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

        font = ImageFont.truetype("/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf", 26)
        small = ImageFont.truetype("/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf", 20)
        header = 96
        canvas = Image.new("RGB", (crop.width, crop.height + header), "white")
        canvas.paste(crop, (0, header))
        d = ImageDraw.Draw(canvas)
        d.text((10, 8), f"{row['row_id']}  {word}  ->  {split}", font=font, fill="black")
        d.text((10, 44), f"book p.{book_page} (PDF p.{book_page + 18})  "
                         f"printed: {word}  gloss: {tsv[word][0]['gloss']}",
               font=small, fill="#333333")
        d.line([(0, header - 1), (canvas.width, header - 1)], fill="#999999", width=2)
        name = f"{row['row_id']}_{word}.png"
        canvas.save(OUT / name)
        manifest.append({"row_id": row["row_id"], "word": word, "split": split,
                         "book_page": book_page, "pdf_page": book_page + 18,
                         "printed_hits": [h[2] for h in hits][:5],
                         "found_by_text_layer": bool(hits), "file": name})

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"crops": len(manifest), "out": str(OUT),
                      "not_located": [m["row_id"] for m in manifest
                                      if not m["found_by_text_layer"]]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
