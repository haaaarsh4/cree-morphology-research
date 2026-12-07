"""Build an FST-validated unseen-form benchmark from lexicon forms absent from training.

Candidate pool: the 46,493 lexicon forms that never occur in training text. A form
is kept only if the GiellaLT analyser returns an analysis without an error flag and
the border generator reproduces the exact surface string. Each item stores the
analysis and the morph-segmented surface, so a future model can be scored on
production of a form whose morphology is known rather than guessed.

Stratified by number of morph boundaries and word length. Writes
`results/unseen_form_benchmark.jsonl`.

    python cree_morphology/datasets/build_unseen_benchmark.py --target 2000
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cree_morphology.datasets.fst_reanalysis import CLEAN, DATA, RESULTS, Gold, strip_tags  # noqa: E402


def words(name: str) -> list[str]:
    out = []
    with (DATA / name).open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out.extend(w for w in (CLEAN.sub("", x).lower() for x in row["text"].split())
                       if len(w) > 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    train_types = set(words("lm_train.jsonl"))
    test_types = set(words("lm_test.jsonl"))
    lexicon = json.loads((DATA / "lexicon.json").read_text(encoding="utf-8"))
    candidates = [w for w in lexicon if w not in train_types and w not in test_types]

    gold = Gold()
    items = []
    for word in candidates:
        marked = gold(word)
        if not marked:
            continue
        analyses = [a for a, _ in gold.analyser.lookup(word.translate(
            str.maketrans({"ā": "â", "ē": "ê", "ī": "î", "ō": "ô", "ū": "û"})))if "Err/" not in a]
        if not analyses:
            continue
        # The border generator can emit a stray outer separator; strip it before
        # counting boundaries (F18: 50 rows were off by one in the first release).
        marked = re.sub(r"\|{2,}", "|", marked).strip("|")
        n_bounds = marked.count("|")
        items.append({
            "word": word,
            "analysis": strip_tags(analyses[0]),
            "segmented": marked,
            "n_morph_boundaries": n_bounds,
            "length": len(word),
        })

    # Stratify: keep the rare zero-boundary words capped, and sample evenly across
    # boundary counts and length buckets.
    rng = random.Random(args.seed)
    buckets: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
    for it in items:
        buckets[(it["n_morph_boundaries"], min(it["length"] // 4, 4))].append(it)
    per_bucket = max(10, args.target // max(1, len(buckets)))
    sample = []
    for key in sorted(buckets):
        rows = buckets[key]
        rng.shuffle(rows)
        sample.extend(rows[:per_bucket])

    out = RESULTS / "unseen_form_benchmark.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for row in sample:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "candidates": len(candidates),
        "fst_valid": len(items),
        "benchmark_items": len(sample),
        "buckets": len(buckets),
        "by_boundaries": dict(collections.Counter(it["n_morph_boundaries"] for it in sample)),
        "mean_length": round(sum(it["length"] for it in sample) / max(1, len(sample)), 2),
    }
    (RESULTS / "unseen_form_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
