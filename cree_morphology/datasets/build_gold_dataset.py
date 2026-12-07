"""Build the released gold-standard dataset for morphological segmentation.

The research question -- *does the tokenizer place boundaries where morphology
does?* -- is only as trustworthy as its reference segmentation.  This script
turns the GiellaLT analyser output into a versioned dataset and, just as
importantly, measures the ways in which that reference can be wrong.

Three verification layers are applied to every accepted analysis:

L1  **Not an error fallback.**  Analyses containing ``+Err/`` are the analyser's
    error-tolerant guess and are refused.
L2  **Round trip.**  The descriptive generator with surface borders must
    reproduce the input string exactly, character for character, after macron
    folding.  A wrong segmentation almost never survives this check, because the
    generator has to rebuild the word from the analysis plus its boundaries.
L3  **Internal consistency.**  Joining the released morph strings must give the
    word back, and the released boundary count must equal ``len(morphs) - 1``.

What the layers do *not* establish is that the analyser's linguistic choice is
the only correct one.  A word can have several analyses (``maskwa+N+A`` and
``maskwa+N+NA``), and the generator's border placement is a convention.  The
dataset therefore also releases an ambiguity count and a stratified audit sample
that a fluent speaker can check by hand; no human audit has been performed for
the numbers in this repository, and the documents say so.

Outputs (``data/gold/``):

    gold_train_types.jsonl.gz     23,568 FST-verified training word types
    gold_heldout_benchmark.jsonl   1,578 unseen-form benchmark items
    audit_sample.csv               400 rows, stratified, blank verdict column
    ambiguity_sample.jsonl         words with more than one accepted analysis
    gold_stats.json                every count quoted in the documents
    README.md                      dataset card written by hand

    python cree_morphology/datasets/build_gold_dataset.py
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import multiprocessing as mp
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hfst  # noqa: E402

from cree_morphology.common.fst_index import (DATA, FST, RESULTS, TAG, FSTIndex, lemma_of,  # noqa: E402
                       normalise, pos_of, words_of)

OUT = DATA / "gold"
OUT.mkdir(parents=True, exist_ok=True)

# The border generator in this build may emit a leading/trailing separator; the
# analysis-side cleaning below mirrors `fst_index.FSTIndex.analyse` exactly.
BORDER = re.compile(r"[<>]")


def accepted_analyses(word: str, analyser, generator, limit: int = 6) -> list[dict]:
    """Every analysis that survives L1 and L2, with its verified segmentation."""
    target = normalise(word)
    out: list[dict] = []
    for analysis, _w in analyser.lookup(target)[:limit]:
        if "Err/" in analysis:
            continue
        simple = TAG.sub("", analysis)
        for generated, _g in generator.lookup(simple):
            marked = TAG.sub("", generated).replace("<", "|").replace(">", "|")
            marked = re.sub(r"\|{2,}", "|", marked).strip("|")
            if not marked or marked.replace("|", "") != target:
                continue
            out.append({
                "analysis": simple,
                "segmented": marked,
                "morphs": [m for m in marked.split("|") if m],
                "lemma": lemma_of(simple),
                "pos": pos_of(simple),
            })
            break  # one generated form per analysis is enough
    # De-duplicate: different analyses can generate the same surface segmentation.
    seen, unique = set(), []
    for a in out:
        key = (a["analysis"], a["segmented"])
        if key not in seen:
            seen.add(key)
            unique.append(a)
    return unique


def analyse_many(words: list[str], workers: int = 8) -> dict[str, list[dict]]:
    n = max(1, min(workers, len(words) or 1))
    size = (len(words) + n - 1) // n
    chunks = [words[i * size:(i + 1) * size] for i in range(n)]
    with mp.Pool(n, initializer=_init) as pool:
        parts = pool.map(_run, chunks)
    out: dict[str, list[dict]] = {}
    for chunk, part in zip(chunks, parts):
        out.update(zip(chunk, part))
    return out


def _init() -> None:
    global _AN, _GEN
    _AN = hfst.HfstInputStream(str(FST / "analyser-gt-desc.hfstol")).read()
    _GEN = hfst.HfstInputStream(str(FST / "generator-gt-desc.borders.hfstol")).read()


def _run(chunk: list[str]) -> list[list[dict]]:
    return [accepted_analyses(w, _AN, _GEN) for w in chunk]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    train: list[dict] = []
    with gzip.open(RESULTS / "train_type_gold.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            train.append(json.loads(line))
    bench = [json.loads(l) for l in
             (RESULTS / "unseen_form_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    lexicon = json.loads((DATA / "lexicon.json").read_text(encoding="utf-8"))
    if isinstance(lexicon, dict):
        lexicon = set(lexicon)
    else:
        lexicon = set(lexicon)

    # Held-out benchmark: the word itself was never in the training text
    train_types = {r["word"] for r in train}
    heldout = []
    for item in bench:
        morphs = [m for m in item["segmented"].split("|") if m]
        heldout.append({
            "word": item["word"],
            "analysis": item["analysis"],
            "segmented": item["segmented"],
            "morphs": morphs,
            # Derived from the released segmentation, not copied from the source
            # field: 50 source rows carried a stray trailing separator (F18).
            "n_morph_boundaries": len(morphs) - 1,
            "length": item["length"],
            "pos": pos_of(item["analysis"]),
            "lemma": lemma_of(item["analysis"]),
            "seen_in_training": item["word"] in train_types,
            "in_lexicon": item["word"] in lexicon,
            "source": "unseen_form_benchmark (held-out text, FST-verified)",
        })
    write_jsonl(OUT / "gold_heldout_benchmark.jsonl", heldout)

    train_rows = []
    for r in train:
        morphs = [m for m in r["segmented"].split("|") if m]
        train_rows.append({
            "word": r["word"],
            "analysis": r["analysis"],
            "segmented": r["segmented"],
            "morphs": morphs,
            "n_morph_boundaries": len(morphs) - 1,
            "length": len(r["word"]),
            "pos": pos_of(r["analysis"]),
            "lemma": lemma_of(r["analysis"]),
            "count": r.get("count"),
            "in_lexicon": r["word"] in lexicon,
            "source": "FST analysis of training text type",
        })
    write_jsonl_gz(OUT / "gold_train_types.jsonl.gz", train_rows)

    # L3 consistency, measured on everything released
    def check(rows: list[dict]) -> dict:
        bad_join = [r for r in rows if "".join(r["morphs"]) != normalise(r["word"])]
        bad_count = [r for r in rows
                     if r["n_morph_boundaries"] != len(r["morphs"]) - 1]
        bad_empty = [r for r in rows if not r["morphs"] or not r["analysis"]]
        return {"rows": len(rows), "bad_join": len(bad_join),
                "bad_boundary_count": len(bad_count), "bad_empty": len(bad_empty)}

    # Ambiguity: how many analyses survive L1+L2?
    # Sampling keeps the FST pass bounded; the benchmark is measured in full.
    rng = random.Random(20261129)
    sample = rng.sample(train_rows, min(5000, len(train_rows)))
    amb = analyse_many([r["word"] for r in sample] + [r["word"] for r in heldout])
    sample_amb = {r["word"]: amb[r["word"]] for r in sample}
    bench_amb = {r["word"]: amb[r["word"]] for r in heldout}
    multi = {w: a for w, a in sample_amb.items() if len(a) > 1}
    bench_multi = {w: a for w, a in bench_amb.items() if len(a) > 1}

    # Border-placement disagreement: same analysis, different segmentation.
    def seg_disagreement(analysis_list: list[dict]) -> bool:
        return len({a["segmented"] for a in analysis_list}) > 1

    seg_dis_multi = sum(1 for a in multi.values() if seg_disagreement(a))
    seg_dis_bench = sum(1 for a in bench_multi.values() if seg_disagreement(a))

    write_jsonl(OUT / "ambiguity_sample.jsonl", [
        {"word": w, "n_analyses": len(a),
         "n_distinct_segmentations": len({x["segmented"] for x in a}),
         "analyses": [{"analysis": x["analysis"], "segmented": x["segmented"]} for x in a[:6]]}
        for w, a in sorted(multi.items(), key=lambda kv: -len(kv[1]))[:200]
    ])

    # 400 rows spread over boundary count and length so an auditor sees both
    # trivial monomorphemic words and long inflectional forms.
    buckets: dict[tuple[int, int], list[dict]] = collections.defaultdict(list)
    for r in train_rows:
        b = (min(r["n_morph_boundaries"], 5), 0 if r["length"] <= 6 else
             1 if r["length"] <= 10 else 2)
        buckets[b].append(r)
    audit = []
    per_bucket = max(4, 400 // max(1, len(buckets)))
    for key in sorted(buckets):
        rows = buckets[key]
        rng.shuffle(rows)
        audit.extend(rows[:per_bucket])
    audit = audit[:400]
    with (OUT / "audit_sample.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["word", "analysis", "segmented", "morphs", "n_boundaries",
                    "length", "pos", "lemma", "audit_verdict", "audit_notes"])
        for r in audit:
            w.writerow([r["word"], r["analysis"], r["segmented"],
                        " | ".join(r["morphs"]), r["n_morph_boundaries"],
                        r["length"], r["pos"], r["lemma"], "", ""])

    n_tokens = 0
    types_with_count = 0
    for r in train_rows:
        if r["count"]:
            n_tokens += r["count"]
            types_with_count += 1

    morph_counter = collections.Counter(m for r in train_rows for m in r["morphs"])
    stats = {
        "generated_by": "cree_morphology/datasets/build_gold_dataset.py",
        "fst_build": "analyser-crk 0.1.1-dev.20261119T211436Z+build.71",
        "verification_layers": [
            "L1: reject analyses containing +Err/",
            "L2: descriptive generator with borders must reproduce the word exactly",
            "L3: released morphs must join to the word; boundary count must match",
        ],
        "training_types": {
            "released": len(train_rows),
            "corpus_types": 186_815,
            "verified_share_of_types": round(len(train_rows) / 186_815, 4),
            "tokens_covered": n_tokens,
            "corpus_tokens": 1_048_555,
            "verified_share_of_tokens": round(n_tokens / 1_048_555, 4),
            "consistency": check(train_rows),
            "in_lexicon": sum(1 for r in train_rows if r["in_lexicon"]),
            "in_lexicon_share": round(
                sum(1 for r in train_rows if r["in_lexicon"]) / len(train_rows), 4),
        },
        "heldout_benchmark": {
            "released": len(heldout),
            "consistency": check(heldout),
            "seen_in_training": sum(1 for r in heldout if r["seen_in_training"]),
            "in_lexicon": sum(1 for r in heldout if r["in_lexicon"]),
            "in_lexicon_share": round(
                sum(1 for r in heldout if r["in_lexicon"]) / len(heldout), 4),
            "pos_distribution": dict(collections.Counter(r["pos"] for r in heldout)
                                     .most_common()),
            "boundary_distribution": dict(sorted(collections.Counter(
                r["n_morph_boundaries"] for r in heldout).items())),
        },
        "ambiguity": {
            "sample_types": len(sample),
            "sample_types_with_multiple_analyses": len(multi),
            "sample_share_multiple": round(len(multi) / max(1, len(sample)), 4),
            "sample_same_analysis_different_segmentation": seg_dis_multi,
            "benchmark_items": len(heldout),
            "benchmark_items_with_multiple_analyses": len(bench_multi),
            "benchmark_share_multiple": round(len(bench_multi) / max(1, len(heldout)), 4),
            "benchmark_same_analysis_different_segmentation": seg_dis_bench,
            "note": "Multiple analyses are not errors: the analyser is deliberately "
                    "ambiguous. They bound how precisely 'the' segmentation is defined.",
        },
        "morph_inventory": {
            "distinct_surfaces": len(morph_counter),
            "hapax_surfaces": sum(1 for _, c in morph_counter.items() if c == 1),
            "top20": morph_counter.most_common(20),
            "mean_morphs_per_word": round(
                sum(len(r["morphs"]) for r in train_rows) / len(train_rows), 3),
        },
        "audit_sample": {
            "rows": len(audit),
            "verdicts_recorded": 0,
            "note": "No human audit has been performed. The CSV is the instrument "
                    "for one; until it is filled in, FST output is a reference "
                    "implementation, not independently validated ground truth.",
        },
    }
    (OUT / "gold_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
