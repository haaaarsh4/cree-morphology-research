"""Build website/assets/data/splits.json for the demos page.

Reads only released artefacts:

  results/e29_export/e29_segmentations.csv   one row per human-key word, one
                                             column per system, cells are the
                                             system's own segmentation
  results/e29_seg/e29_r5_s0_grid.json        the trained model's output on the
                                             same words (grid step 5.0, seed 0)

Nothing is invented here: a system that declined to cut a word is stored with a
single piece, and a system that never saw the word is simply absent.
"""

import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "results" / "e29_export" / "e29_segmentations.csv"
GRID_PATH = ROOT / "results" / "e29_seg" / "e29_r5_s0_grid.json"
OUT_PATH = ROOT / "website" / "assets" / "data" / "splits.json"

# column in the export -> (id used by the page, label, one-line description)
E28_COLUMNS = [
    ("bpe_e28", "bpe_e28", "BPE, E28 arm", "The E28 BPE baseline: pair merges learned on the gold training split."),
    ("unigram", "unigram", "Unigram", "A unigram vocabulary chosen by how well whole words rebuild from it."),
    ("unigram_sample", "unigram_sample", "Sampled unigram", "Unigram, with the split sampled from its distribution rather than the best path."),
    ("morfessor", "morfessor", "Morfessor", "Storage cost against combination cost, resolved into stems and endings."),
    ("induced_fert", "fertility", "Unigram, fertility-tuned", "Unigram with its temperature tuned to a target characters-per-piece rate."),
    ("barrier_unigram", "barrier", "Barrier BPE", "BPE merges learned with a barrier at every cut a unigram tokenizer proposes."),
    ("paradigm", "paradigm", "Paradigm induction", "Stems and endings learned as paradigm tables, then applied to new words."),
    ("position", "position", "Prefix, stem and suffix pieces", "A vocabulary of frequent prefixes, stems and suffixes counted separately, so a piece carries the slot it fills."),
    ("fst", "fst", "The analyser (FST)", "The hand-built transducer. It declines words outside its dictionary."),
]

UNUSABLE = {"", "PENDING", "NOT_RUN"}


def pieces(cell):
    """Return the pieces of a cell, or None when the system produced nothing."""
    cell = (cell or "").strip()
    if cell in UNUSABLE or cell.lower().startswith("no output"):
        return None
    if "|" in cell:
        return [p for p in cell.split("|") if p]
    return [cell]


def main():
    rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8-sig", newline="")))
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    grid_words = grid.get("segments", {})

    words = {}
    for row in rows:
        word = (row.get("word") or "").strip()
        if not word:
            continue
        entry = {"systems": {}}
        for column, sid, _label, _note in E28_COLUMNS:
            ps = pieces(row.get(column))
            if ps:
                entry["systems"][sid] = ps
        if word in grid_words:
            entry["systems"]["e29"] = list(grid_words[word])
        words[word] = entry

    models = []
    for _column, sid, label, note in E28_COLUMNS:
        models.append({
            "id": sid,
            "label": label,
            "group": "The analyser" if sid == "fst" else "Released baselines",
            "note": note,
            "coverage": sum(1 for w in words.values() if sid in w["systems"]),
            "cuts": sum(1 for w in words.values() if len(w["systems"].get(sid, [])) > 1),
        })
    models.append({
        "id": "e29",
        "label": "E29 chunker, trained here",
        "group": "Trained here",
        "note": "The chunker from the E29 block, arm r5, targeting about five characters per unit, one seed, run on the same key words.",
        "coverage": sum(1 for w in words.values() if "e29" in w["systems"]),
        "cuts": sum(1 for w in words.values() if len(w["systems"].get("e29", [])) > 1),
    })

    payload = {
        "meta": {"words": len(words)},
        "models": models,
        "words": words,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH.relative_to(ROOT)}: {len(words)} words, {len(models)} systems")
    for m in models:
        print(f"  {m['label']:<34} {m['coverage']:>4} words, {m['cuts']:>4} cut")


if __name__ == "__main__":
    main()
