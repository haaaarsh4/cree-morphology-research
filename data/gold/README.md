# Gold dataset: FST-verified Plains Cree segmentation

Released by `code/build_gold_dataset.py`. Full method and limitations:
[`../../docs/GOLD_STANDARD.md`](../../docs/GOLD_STANDARD.md).

## Files

| file | rows | contents |
| --- | --- | --- |
| `gold_train_types.jsonl.gz` | 23,568 | training word types the analyser verifies |
| `gold_heldout_benchmark.jsonl` | 1,578 | unseen-form benchmark items |
| `audit_sample.csv` | 378 | stratified sample for a fluent-speaker audit; verdict columns blank |
| `ambiguity_sample.jsonl` | 200 | words with more than one accepted analysis |
| `gold_stats.json` | — | all counts, verification results, licence-independent metadata |

## Schema

```json
{"word": "maskwak", "analysis": "maskwa+N+NA+Pl", "segmented": "maskwa|k",
 "morphs": ["maskwa", "k"], "n_morph_boundaries": 1, "length": 7,
 "pos": "N", "lemma": "maskwa", "count": 12, "in_lexicon": true,
 "source": "FST analysis of training text type"}
```

`segmented` uses `|` at surface morpheme boundaries; `morphs` is the same
information split into a list; joining `morphs` reproduces the word under the
macron→circumflex fold.

## How a row was accepted

1. The analyser returned an analysis without `+Err/`.
2. The descriptive generator with borders reproduced the word exactly.
3. The released morphs join to the word, and the boundary count equals
   `len(morphs) − 1`.

All three are checked for every row; `gold_stats.json` reports zero failures.
Two transducers are used: `analyser-gt-desc.hfstol` and
`generator-gt-desc.borders.hfstol`, GiellaLT `lang-crk` build 2026-11-19.

## What it is not

- **Not human-checked.** No speaker has audited it; `audit_sample.csv` is empty.
- **Not unique.** 7.8% of sampled training types and 9.5% of benchmark items accept
  more than one analysis; 116 benchmark items accept more than one segmentation.
  Exact agreement therefore caps at 92.6%.
- **Not a negative lexicon.** A rejected form is unlabelled, not a non-word.

## Licence

CC BY 4.0 (see `../../LICENSE-DATA.md`). Cite the repository via `CITATION.cff`.

## Rebuild

```bash
python code/build_gold_dataset.py
python -m unittest discover -s tests
```
