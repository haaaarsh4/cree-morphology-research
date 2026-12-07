# E29 results export

Generated 2026-12-01T14:29Z by `code/e29_export.py`. **Nothing here was committed;
nothing here was trained by this script.**

## Status vocabulary

| marker | meaning |
|---|---|
| a number | a real measurement from an existing artefact |
| `PENDING` | an E29 cell that needs the E29 grid (not yet approved/run) |
| `NOT_RUN` | StateMorph: verified to exist, but not runnable here (see below) |
| `NA` | not applicable by design (the FST has no LM run) |
| `REAL: E28 run, different training data` | an E28 number, kept as a reference row only |

## Sources

* Key/ruler: `data/human_key/cree_splits_v1.csv` — 469 rows,
  463 distinct Plains Cree words; dev 100 (`random.Random(23)`),
  test 363, of which **45 are independent** of the FST-lineage sources.
* A/B/C buckets: **recomputed** from `data/lm_train.jsonl` counts with the E28
  rule and asserted to equal the sizes recorded in `results/e28_buckets.json`
  ({'A_unseen_stem_known_ending': 1424, 'B_unseen_stem_unknown_ending': 4, 'C_seen_stem': 150}). There is no CSV that stores bucket labels; the
  JSON stores sizes and per-arm per-bucket seed values, not per-word labels.
* E28 LM values: `results/e28_summary.json` (`lm`, `intrinsic`, `buckets`).
* E28 tokenizer segmentations: `results/e28_tokenizers/<arm>.json`.
* FST: live `code/fst_index.py` analysis, used **only** as a ruler.

## Files

1. `e29_master_per_run.csv` — one row per (arm, seed). E28 arms have real
   per-seed rows (10 seeds each); E29 arms have 11 × 10 rows whose
   only real columns are the planned parameter counts.
2. `e29_master_summary.csv` — one row per model: mean, SD, Δ vs BPE, paired t,
   raw p, Holm p, the preregistered success flag and the 0.02 floor.
   Holm is computed **within** the registered family only
   (8 dictionary-free arms: char, stride4, e29_r3, e29_r5, e29_r8, e29_nomdl, e29_frozen, morfessor);
   E28 rows are labelled as references and are not in the family.
3. `e29_segmentations.csv` — every key word, one column per model, next to the
   human key. FST rows with no analysis are marked explicitly.
4. `e29_boundary_f1.csv` — strict boundary P/R/F1 on the 45-word independent
   subset and the full 363-word test set, with the unanalysed-word handling
   stated per row, plus random boundaries at Morfessor's matched rate.
5. `README.md` — this file.

## Which rows are competitors, which are rulers

* **Dictionary-free competitors**: every `e29_*` arm, `bpe`, `char`, `stride4`,
  the length-oracle controls (controls, not candidates), and Morfessor.
* **Ruler**: the FST, and the human key itself. Neither is dictionary-free and
  neither competes; the FST row exists only to score segmentations.
* **Not a competitor**: `bpe_lenoracle` / `char_lenoracle` are leaky controls
  that exist to price length information; they can never make a claim.

## StateMorph

Verified: Nouri & Yangarber's StateMorph baseline is published
(SLSP 2017) and the authors' package is downloadable
(`nlp.cs.helsinki.fi/morpho/StateMorph.tar.gz`). It is **Java 1.7**, built on
**Twister** (Hadoop-style MapReduce) with **JPPF** for parallel runs; the
archive contains compiled classes, no licence file, and no stand-alone script.
`java` is not installed on this machine, so it is **not runnable here** and it
was **not reimplemented** and **no number was invented** for it. Its input is an
uncased word list (dictionary-free, unsupervised, MDL over states), so it would
qualify as a competitor if a JVM were available.
