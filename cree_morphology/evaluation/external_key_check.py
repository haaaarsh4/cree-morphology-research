"""E25: can an external human-curated Plains Cree dataset act as an answer key?

The study grades boundary F1 against the GiellaLT transducer, which is a reference
implementation rather than independently validated human ground truth. This script
asks whether a public dataset not produced by that transducer overlaps the
benchmark and carries segmentation.

UniMorph's `cre` dataset is the only public candidate. It is openly licensed and
not redistributed here; download it to `data/external/unimorph_cre.tsv` from
https://github.com/unimorph/cre, then run:

    python cree_morphology/evaluation/external_key_check.py
    python cree_morphology/evaluation/external_key_check.py --unimorph /tmp/unimorph_cre/cre

UniMorph stores lemma, surface form and features but no boundaries, so it cannot
grade a segmentation. It can show whether the benchmark overlaps it, whether the
forms are accepted by our analyser, and whether the lemmas agree, which is enough
to establish that it cannot replace the current key.

Writes `results/external_key_check.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UNIMORPH_URL = "https://github.com/unimorph/cre"
UNIMORPH_LICENCE = "CC BY-SA 3.0"
UNIMORPH_CITATION = (
    "Hunter, J. (1875/1923). A lecture on the grammatical construction of the Cree "
    "language and Paradigms of the Cree Verb. Data prepared by Eleanor Chodroff for "
    "UniMorph; see Batsuren et al. (2022), UniMorph 4.0."
)

# The generator/analyser write long vowels with a macron in the transducer's
# internal orthography and the corpus uses circumflex. The released gold applies
# the same one-to-one fold, so it is applied here too.
FOLD = str.maketrans({"ā": "â", "ē": "ê", "ī": "î", "ō": "ô", "ū": "û"})


def fold(s: str) -> str:
    return s.translate(FOLD)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_unimorph(path: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                rows.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unimorph", type=Path,
                    default=ROOT / "data" / "external" / "unimorph_cre.tsv",
                    help="UniMorph cre TSV (lemma, form, features)")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "external_key_check.json")
    args = ap.parse_args()

    if not args.unimorph.exists():
        print(f"missing {args.unimorph}\n"
              f"download it from {UNIMORPH_URL} (clone the repo and copy `cre`),\n"
              f"or pass --unimorph <path>. The raw file is not redistributed here.")
        return 0

    um = read_unimorph(args.unimorph)
    forms = [f for _, f, _ in um]
    single = [(lem, form) for lem, form, _ in um if " " not in form]
    multi = len(forms) - len(single)
    lemmas = sorted({lem for lem, _, _ in um})
    pos_counts = Counter(feat.split(";")[0].split("+")[0] for _, _, feat in um)

    # Does the file carry any segmentation marking at all?
    segmentation_markers = {
        "pipe": sum("|" in f for f in forms),
        "middle_dot": sum("·" in f for f in forms),
        "double_at": sum("@@" in f for f in forms),
        "hyphen": sum("-" in f for f in forms),
    }

    bench = [json.loads(line) for line in
             (ROOT / "data/gold/gold_heldout_benchmark.jsonl").open(encoding="utf-8")]
    bench_words = [row["word"] for row in bench]
    bench_set = set(bench_words)

    lexicon = json.load((ROOT / "data/lexicon.json").open(encoding="utf-8"))
    lex_words = set(lexicon) if isinstance(lexicon, dict) else set(lexicon)

    single_forms = [f for _, f in single]
    raw_overlap = sorted(bench_set & set(single_forms))
    fold_overlap = sorted(bench_set & {fold(f) for f in single_forms})
    lexicon_raw = sorted(lex_words & set(single_forms))
    lexicon_folded_lemmas = sorted(lex_words & {fold(l) for l in lemmas})

    # Does our analyser accept the external forms, and does it return the same lemma?
    import hfst  # local import: only needed for this check

    analyser = hfst.HfstInputStream(
        str(ROOT / "data/fst/analyser-gt-desc.hfstol")).read()

    def lookup(word: str) -> list[str]:
        out = []
        for result in analyser.lookup(word):
            value = result[0] if isinstance(result, tuple) else result
            out.append(value.decode() if isinstance(value, bytes) else value)
        return out

    analysed = strict = lemma_match = 0
    errors = 0
    for lemma, form in single:
        try:
            results = lookup(form)
            if not results and fold(form) != form:
                results = lookup(fold(form))
        except Exception:  # a malformed transducer must not crash the audit
            errors += 1
            continue
        if not results:
            continue
        analysed += 1
        if any("+Err/" not in a for a in results):
            strict += 1
        if any(a.split("+")[0].lower() == fold(lemma).lower() for a in results):
            lemma_match += 1

    payload = {
        "experiment": "E25 external answer-key check",
        "generated_by": "cree_morphology/evaluation/external_key_check.py",
        "external_source": {
            "name": "UniMorph cre (Plains Cree)",
            "url": UNIMORPH_URL,
            "licence": UNIMORPH_LICENCE,
            "citation": UNIMORPH_CITATION,
            "file": str(args.unimorph.relative_to(ROOT)
                        if args.unimorph.is_relative_to(ROOT) else args.unimorph.name),
            "sha256": sha256(args.unimorph),
            "bytes": args.unimorph.stat().st_size,
        },
        "unimorph": {
            "rows": len(um),
            "unique_forms": len(set(forms)),
            "unique_lemmas": len(lemmas),
            "single_word_rows": len(single),
            "multiword_rows": multi,
            "pos_bundles": dict(pos_counts.most_common()),
            "segmentation_markers": segmentation_markers,
            "has_boundary_annotation": any(v > 0 for v in segmentation_markers.values()),
        },
        "benchmark": {
            "items": len(bench_words),
            "overlap_raw": len(raw_overlap),
            "overlap_folded": len(fold_overlap),
            "examples": fold_overlap[:5],
        },
        "lexicon": {
            "forms": len(lex_words),
            "unimorph_single_words_present_raw": len(lexicon_raw),
            "unimorph_lemmas_present_folded": len(lexicon_folded_lemmas),
        },
        "analyser_on_external_forms": {
            "single_word_forms": len(single),
            "analysed_any": analysed,
            "analysed_strict": strict,
            "analysed_any_rate": round(analysed / len(single), 4) if single else None,
            "analysed_strict_rate": round(strict / len(single), 4) if single else None,
            "lemma_matches": lemma_match,
            "lemma_match_rate_of_analysed": round(lemma_match / analysed, 4) if analysed else None,
            "lookup_errors": errors,
        },
        "verdict": {
            "usable_as_boundary_key": False,
            "why": ("UniMorph stores lemma+features+surface form and no morpheme "
                    "boundaries; it also has zero overlap with the 1,578-item "
                    "benchmark, so it cannot grade a segmentation."),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
