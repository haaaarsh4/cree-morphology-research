# Morphology-aware tokenization for Plains Cree

A self-contained research project on whether tokenization helps a language model
generalise to Plains Cree word forms it has never seen. It imports no code from the
surrounding project: the inputs are the corpus, lexicon and GiellaLT transducers in
`data/`, and every output is in `results/`.

**Status**: complete on CPU (E3, the 14B ablation, remains unrun; the H100s on this
node are fully committed to other jobs). The headline is a precise negative result: **vocabulary size is what helps the model, not morphology.**
At a 1,024-token budget a morphology-derived vocabulary passed the pre-registered
success rule (−0.337 bits/char, seed-level t −10.5) — and then failed its own
4,000-step replication (+0.113 in the other direction, with clearly worse held-out
text). Both results are reported.

**The dictionary-free question** is answered separately in §2.6 and
`docs/UNSUPERVISED_STRUCTURE.md` (E16–E19). A unigram-LM tokenizer induced from raw
text — no FST, no lexicon, no tags — reaches boundary F1 **0.428** at 1,024 pieces,
against **0.410** for a vocabulary built from the FST and **0.420** for standard BPE,
and stem-conditioned corpus statistics pick the correct final morph **22.8%** of the
time against 3.5% for frequency alone. But the induced vocabulary does **not** improve
the model: +0.039 bits/char at 2,000 steps (t 1.31) and +0.053 at 4,000 (t 1.08)
against matched BPE. **The structure is learnable without the dictionary; the
model-level benefit is not there for either vocabulary.**

---

## 1. The question and the rules for answering it

Plains Cree is polysynthetic: one word can carry a stem, preverbs and a chain of
inflectional suffixes. In this corpus **25.6% of held-out word tokens are unseen in
training**.

> Does boundary-aligned subword tokenization improve a Cree language model's ability
> to handle unseen compositional word forms, at matched vocabulary, data, steps and
> seeds?

The project was also commissioned with a broader question, which the experiments above
answer only indirectly because they used the FST as supervision:

> Can a model learn the internal structural relationships of Cree words without a
> fully annotated morphological dictionary or a manually constructed analyzer?

E16–E19 answer that one directly, with the FST demoted to an answer key (§2.6).

Fixed before the runs, so the analysis cannot drift afterwards:

| rule | commitment |
| --- | --- |
| primary intrinsic metric | boundary F1 against FST gold on 1,578 validated unseen forms |
| primary model metric | bits per character of a verified unseen form placed in a POS-matched held-out sentence, with the original seen word as paired control |
| replication unit | the seed, three per arm; item-level intervals are descriptive |
| success | beat the matched baseline on the primary metric with seed-level \|t\| ≥ 4 and no held-out loss |
| failure | report the null; do not search for a better-looking probe |

`docs/DIRECTION_CHECK.md` maps every experiment to this question.

## 2. What was found

### 2.1 Alignment is bounded by vocabulary coverage

Boundary F1 against FST gold on 1,578 FST-validated unseen forms:

| tokenizer | vocab | boundary P | boundary R | boundary F1 | morph coverage | pieces/word |
| --- | --- | --- | --- | --- | --- | --- |
| chance, count-matched | — | 0.212 | 0.212 | 0.212 | — | — |
| standard BPE | 642 | 0.258 | 0.826 | 0.393 | 0.349 | 6.87 |
| barrier BPE (FST gold) | 642 | 0.266 | 0.804 | 0.400 | — | 6.53 |
| morph vocabulary | 642 | 0.232 | 0.863 | 0.366 | 0.608 | 7.81 |
| standard BPE | 1,066 | 0.283 | 0.812 | 0.420 | 0.427 | 6.25 |
| morph vocabulary | 1,066 | 0.267 | 0.880 | 0.410 | **0.663** | 7.04 |
| standard BPE | 4,138 | 0.296 | 0.619 | 0.400 | 0.549 | 4.83 |
| morph vocabulary | 4,138 | 0.386 | 0.889 | **0.538** | **0.779** | 5.22 |
| morph vocabulary, full inventory | 7,588 | 0.453 | 0.890 | **0.600** | 0.826 | 4.61 |
| FST oracle | — | 1.000 | 1.000 | 1.000 | 1.000 | 2.83 |

Two findings the earlier phase could not make:

1. **The barrier method was mis-supervised, not wrong.** With real FST barriers it
   gains +0.030 F1 over heuristic barriers (CI 0.023–0.035) and edges standard BPE
   (+0.006, CI −0.001–0.014).
2. **The binding constraint is vocabulary size.** A 600-piece morph vocabulary aligns
   *worse* than BPE because it covers only 61% of benchmark morphemes; at 4,138
   pieces it reaches 0.538 with 78% coverage; the full 7,588-piece inventory reaches
   0.600. Where the vocabulary covers a word, the encoder is essentially perfect:
   F1 **0.981** on the 157 items whose morphs are all known.

### 2.2 Vocabulary size is the dominant model-level factor

1.9M-parameter transformer, parameters matched across budgets (642→`d`192,
1,024→188, 4,096→160; all within 0.5%), identical data and seeds, 2,000 steps:

| arm | vocab | pieces/word | B3 unseen-form BPC | B1 held-out BPC | B1 unseen-token BPC |
| --- | --- | --- | --- | --- | --- |
| standard BPE | 642 | 6.87 | 5.022 | 3.785 | 4.350 |
| standard BPE | 1,066 | 6.25 | 4.969 | 3.786 | 4.381 |
| standard BPE | 4,138 | 4.83 | **4.436** | **3.517** | **4.301** |

Going from 642 to 4,138 tokens at the same parameter count improves the primary
metric by **0.586 bits/char** (seed-paired t −58.6) and held-out text by 0.268.
That is 9–15× larger than every tokenizer difference measured at a fixed budget. The
model's problem is representational capacity per word, not where the boundaries go.

### 2.3 The one apparent win, and why it did not survive

At 1,024 pieces and 2,000 steps the morph vocabulary beat standard BPE on all three
seeds:

| arm (1,024 pieces, 2,000 steps) | B3 target | B1 all | B1 unseen | seed-paired Δ |
| --- | --- | --- | --- | --- |
| standard BPE | 4.969 | 3.786 | 4.381 | — |
| morph vocabulary | **4.631** | **3.741** | **4.327** | **−0.337, t −10.5** |

That passes every clause of the pre-registered rule. Because the effect was 2–7×
larger than anything in E12, the same pair was re-trained for 4,000 steps:

| arm (1,024 pieces, 4,000 steps) | B3 target | B1 all | B1 unseen | seed-paired Δ |
| --- | --- | --- | --- | --- |
| standard BPE | **4.325** | **3.418** | **3.967** | — |
| morph vocabulary | 4.438 | 3.789 | 4.283 | **+0.113, t 1.5** |

The sign reverses, and the morph arm's held-out text is much worse (+0.372 all,
+0.316 unseen). Both arms improve with training; standard BPE improves far more
(−0.643 vs −0.193). At 4,138 pieces and 2,000 steps there is no win either (Δ +0.024,
held-out +0.236 worse). The honest reading is **no robust model-level advantage**:
the 1,024-piece result is an interaction with an undertrained model, where whole-word
morph pieces help before BPE has learned the same spans.

### 2.4 Two follow-up hypotheses, both negative

| experiment | result |
| --- | --- |
| train on the cleanest 250k words by FST-verified share, matched token count | **worse**: +0.069 BPC (t 3.49), held-out +0.079; selecting analysable text narrows the domain |
| allomorph-aware vocabulary via surface clustering | **rejected before training**: F1 0.310/0.314 vs 0.366, coverage 0.417/0.372 vs 0.608 (F19) |

### 2.5 Most of the corpus has no standard morphology

| population | FST-verified | share |
| --- | --- | --- |
| training types | 23,568 / 186,815 | **12.6%** |
| training tokens | 282,007 / 1,048,555 | **26.9%** |
| held-out types | 1,191 / 11,102 | 10.7% |
| unseen held-out tokens | 373 / 6,822 | **5.5%** |

Three quarters of training tokens carry no morphological supervision, and the
corpus's own unseen split is mostly spelling variants rather than novel morphology.

### 2.6 Can the structure be learned without the dictionary?

Five dictionary-free learners were built from raw corpus counts, with the FST used
**only** to score them (`docs/UNSUPERVISED_STRUCTURE.md`). Boundary F1 on the same
1,578 items; chance is 0.212:

| learner | needs | boundary F1 | verdict |
| --- | --- | --- | --- |
| free-unit duality (free word **and** affix) | counts | 0.223 | above chance, far below BPE |
| affix recurrence only (E16 ablation) | counts | 0.154 | the free-word half is what helped |
| recurrent substrings on both sides | counts | 0.088 | fails |
| branching entropy | counts | 0.060 | below chance |
| unigram MDL (EM + Viterbi) | counts | 0.249 | degenerates to characters (F22) |
| **unigram-LM tokenizer, 1,024 pieces** | counts | **0.428** | **matches the dictionary** |
| unigram-LM tokenizer, 4,096 pieces | counts | 0.422 | longest-match encoding falls to 0.328 |

So the alignment is free: at 1,024 pieces the induced vocabulary is as good as the
FST-derived one (0.428 Viterbi / 0.410 longest-match vs 0.410) and better than BPE
(0.420). A stem-conditioned count model also ranks the correct final morph first
22.8% of the time against a 3.5% frequency baseline (MRR 0.340 vs 0.159).

It does not buy the model anything:

| 1,024 pieces | B3 unseen-form BPC | vs matched BPE | held-out Δ |
| --- | --- | --- | --- |
| standard BPE, 2,000 steps | 4.969 | — | — |
| FST morph vocabulary, 2,000 steps | **4.631** | −0.337 (t −10.5) | −0.046 |
| induced vocabulary, 2,000 steps | 5.008 | +0.039 (t 1.31) | +0.016 |
| standard BPE, 4,000 steps | **4.325** | — | — |
| FST morph vocabulary, 4,000 steps | 4.438 | +0.113 (t 1.53) | +0.372 |
| induced vocabulary, 4,000 steps | 4.378 | +0.053 (t 1.08) | +0.054 |

At 4,000 steps the induced vocabulary is statistically indistinguishable from the FST
one on the benchmark (−0.060, t −1.42) and **0.317 bits/char better on held-out text**,
because its units are chosen by how the corpus writes words and so do not fragment
frequent words the way canonical morph surfaces do (F19). The induced tokenizer is the
safer of the two and costs no annotation — but neither beats matched BPE, so
"alignment does not predict model benefit" is now a measured result, not a caveat.

One further piece of evidence points the same way. The 642-token model's own
per-character surprisal marks real morph boundaries (AUC 0.587 against a 0.494
within-word permutation null), while the 4,138-token model's does not (0.500 against
0.509). Boundary information in the model is a by-product of having to split words
finely, and it disappears once the vocabulary can swallow whole words.

### 2.7 Is the 2,000-step morphology win just a finer tokenizer?

The FST vocabulary is finer than BPE at the same budget (7.04 vs 6.26 pieces/word),
which was the last untested explanation for its 2,000-step advantage. E20 removes it
(`docs/GRANULARITY_CONTROL.md`). Three controls reach the FST arm's measured
fertility at the same 1,066-token budget and the same parameter count, differing from
their baseline only in the encoder:

| 2,000 steps, 1,066 tokens | fertility | pieces emitted | B3 BPC | Δ vs BPE |
| --- | --- | --- | --- | --- |
| standard BPE | 6.26 | 1,062 | **4.969** | — |
| FST morph vocabulary | 7.04 | 1,066 | **4.631** | **−0.337 (t −10.5)** |
| rank cut, 512 merges | 7.03 | 550 | 5.160 | +0.191 |
| merge dropout, p 0.10 | 7.08 | 1,025 | 5.349 | +0.381 |
| induced, fertility-matched | 7.05 | 459 | 5.114 | +0.145 |

Fertility on its own is worse than neutral, and the FST arm is 0.48 bits/char ahead
of the closest control — 2.5 times the minimum detectable effect. At 4,000 steps the
rank-cut and fertility-matched controls are indistinguishable from BPE (+0.014 and
−0.038), the stochastic one is still 0.321 behind, and the FST arm is 0.113 behind —
so the fertility-matched induced vocabulary is then 0.151 bits/char *better* than the
FST one (t −4.16, held-out −0.314).

So the 2,000-step advantage is morphological, it passes the pre-registered rule, and
what removes it is training length. Morphological tokenization substitutes for
training, and the substitution value goes to zero. A structural reason explains why no
control can imitate it: at a fixed piece budget BPE can be fine-grained,
deterministic or inventory-complete, but not all three; 1,066 short morphs are all
three at once only because Cree morphology is short and numerous.

### 2.8 Discovering structure is not reusing it — the central new result

The commissioned question contains three claims, and E21 separates them
(`docs/THREE_QUESTIONS.md`). **Discover** works: boundary placement at 1,024 pieces is
at dictionary parity (induced 0.410 vs FST 0.410, BPE 0.420, chance 0.212), though only
**17.7%** of the induced pieces are exactly an attested morph (BPE 0.159), covering
55.6% of morph tokens and 2.4% of morph types — the frequent morphs and a great deal
else.

**Reuse fails, and this is the important new result.** Splitting the 1,578 items by what
they require (395 monomorphemic, 731 with every morph attested, 437 requiring a known
suffix on a new stem) shows that **63%** of the FST vocabulary's 2,000-step gain comes
from all-morphs-known items (−0.436 within bucket, t −7.72; −0.214 of the −0.337 total),
while at 4,000 steps the composition bucket supplies **56% of its loss** (+0.064 of
+0.113; +0.222 vs BPE, t 2.77) and is where it trails BPE most. The arm is best where
nothing new has to be composed and worst where it does, which is the signature of
familiarity with seen pieces, not of morphological generalisation.

**Benefit** is therefore *yes, durably, once the inventory is repaired — and not
through reuse*. The dictionary vocabulary's 2,000-step advantage is real and
morphological (§2.7) but is made of familiarity with attested pieces, so it expires.
Repairing the inventory (§2.9) produces a durable gain at both budgets, and at ten
seeds a dictionary-free vocabulary passes the same rule at 4,000 steps (§2.10). What
never appears is a compositional advantage: the gain is smaller where a known ending
must attach to a new stem, which is the opposite of what morphological reuse would
predict.

### 2.9 Repairing it: a subword fallback improves the model (E22/E22b)

E21's failure has a cause that can be repaired without touching the model. Both
diagnoses — character fallback on an unseen stem, and canonical/allomorph mismatch
— were tested under a pre-registered rule, then extended to ten seeds
(`docs/REUSE_REPAIR.md`). Mean benchmark BPC, seeds in parentheses:

| arm | 2,000 steps | 4,000 steps | change |
| --- | --- | --- | --- |
| standard BPE (10) | 4.9628 | 4.3949 | −0.568 |
| FST morph vocabulary (3) | **4.6313** | 4.4382 | **−0.193** |
| **morph + BPE fallback (10)** | 4.8112 | **4.2521** | **−0.559** |
| allomorph-expanded (3) | 4.7942 | 4.4885 | −0.306 |

Adding the standard BPE merges as a fallback for unseen stems takes the composition
bucket from the dictionary vocabulary's worst (+0.222, t 2.77) to a small gain
(−0.081, t −3.00); gives the hybrid the best intrinsic boundary alignment at the
budget (F1 0.451 vs 0.420); and restores a **normal learning rate** (−0.559 against
standard's −0.568, where the pure morph arm manages −0.193), so the gain is no longer
traded away with training.

At ten seeds, with the baselines extended too, the hybrid **passes the pre-registered
rule at both budgets**: aggregate −0.1516 (t −6.91) at 2,000 steps and **−0.1429
(t −5.75)** at 4,000, held-out +0.016 (inside the 0.05 limit) and unseen held-out
*improving* by 0.018. It is the first morphological arm in this study to clear the
rule at 4,000 steps. It is not the only arm that clears it: the ten-seed extension in
§2.10 shows that a dictionary-free vocabulary fitted at the same fertility also passes
at 4,000 steps, so the late benefit is not exclusive to morphology.

Two things it still does not do. It is **not compositional reuse**: the compositional
gain (−0.081) is smaller than the familiar-item gain (−0.205) and below its own bar.
And a **tokenizer swap on the pretrained 4,000-step model** is neutral overall
(+0.0076, t 0.95) and significantly worse on the composition bucket (+0.033, t 4.02),
so the missing skill is not "the model has not learned to compose yet". Allomorph
expansion still fails outright (+0.242, t 13.59), which confirms the dilution
mechanism (F19) at the model level.

### 2.10 Powering every comparison, and the two audits that came after (E20b/E23/E24)

Three gaps were left open by the first archive. All three are now closed, and one of
them changes a conclusion.

**E20b — the granularity controls were underpowered.** E22b took the hybrid and its
baselines to ten seeds; the E20 controls were still at three. The same seven extra
seeds were run for all six control arms (42 trainings). At ten seeds the controls are
*worse* than BPE and now significantly so at 2,000 steps: rank cut +0.137 (t 5.63),
merge dropout +0.328 (t 12.93), fertility-matched induced +0.171 (t 4.18), against the
FST vocabulary's −0.337. **The granularity explanation is dead at ten seeds, not just
at three.** At 4,000 steps the picture is more interesting: the FST vocabulary is
+0.113 (fails) but the **dictionary-free, fertility-matched induced vocabulary passes
the pre-registered rule — −0.0882, t −4.90, held-out +0.036 all and −0.066 unseen.**
So the durable 4,000-step benefit is real for two arms, one morphological and one
induced without any dictionary, which is the strongest form of the project's
"annotation buys alignment, not benefit" result. `docs/GRANULARITY_CONTROL.md` §8.

**E23 — what the strict FST rule excludes, in Cree terms.** Every coverage number in
this project counts a form as verified only when a clean analysis regenerates the exact
surface. The analyser's own error pathways give a second, weaker opinion. Relaxing to
them recovers **2.4%** of the benchmark's 46,409-form candidate pool (1,112 forms: 899
fragment tolerance, 213 orthographic), raises corpus coverage from 12.62% of types /
26.89% of tokens to an estimated 18.3% / 30.1%, and among the 5,589 unseen held-out
types lifts verification from 6.5% to 8.7% — of those 124 recovered forms, 81 are
orthographic and 43 fragment-only. The strict gold is conservative, but it is not
throwing away a large legitimate Cree population, and all 1,578 released benchmark
items still pass the strict rule. `docs/GOLD_STANDARD.md`.

**E24 — the decomposition's headline shares are beyond chance, but not uniquely
morphological.** A 5,000-draw permutation null shows the FST vocabulary's 63% gain
concentration (p = 0.0002) and 56% loss concentration (p = 0.0002) are not artefacts of
bucket size. It also shows that *every* control concentrates its deviation on the
familiar-item bucket, so the 63% is a property of where per-item deltas are large, not
of morphology. What is unique is the composition bucket at 4,000 steps: only the FST
arm's late deficit concentrates there beyond chance. `docs/THREE_QUESTIONS.md` §2.1.

## 3. The gold dataset (and what "accurate" means here)

`data/gold/` releases **every verified analysis** used in the study:

| file | rows |
| --- | --- |
| `gold_train_types.jsonl.gz` | 23,568 |
| `gold_heldout_benchmark.jsonl` | 1,578 |
| `audit_sample.csv` | 378 (stratified; verdicts blank) |
| `ambiguity_sample.jsonl` | 200 |
| `gold_stats.json` | every count |

Each row passed three checks: no `+Err/` fallback; the descriptive generator with
borders reproduces the word exactly; the released morphs join to the word with a
consistent boundary count. All 1,578 benchmark forms are in the lexicon and none
occurs in training or test text.

It is a **reference implementation, not human ground truth**: 7.8% of sampled
training types and 9.5% of benchmark items accept more than one analysis, and 116
benchmark items accept more than one segmentation, which caps exact agreement at
92.6%. No fluent-speaker audit has been performed; the audit sheet is the blank
instrument. See `docs/GOLD_STANDARD.md`. The external search for a human-annotated
key, and the measured attempt to use one, are in `docs/INDEPENDENT_VALIDATION.md`:
UniMorph's Plains Cree data has no boundaries and zero overlap with the benchmark, so
every boundary number remains FST agreement, not speaker agreement.

## 4. Reproducibility and scope

- 168 model trainings (28 arms, 3 or 10 seeds each), all on CPU, seeds fixed, sentence order
  fixed within a seed, BPC everywhere so tokenizations are comparable.
- Budget-family runs use 2,000 steps because the shared cluster was heavily loaded;
  the 1,024 pair has a 4,000-step replication. Step counts are reported with every
  number and are never pooled across lengths.
- `results/manifest.json` hashes every text artefact; `bash scripts/check_release.sh`
  compiles, runs the full invariant suite, verifies hashes and checks for path leaks.
- Model checkpoints (66 files, ~1.5 GB total) are git-ignored but regenerable from
  the seeds.

## 5. What this establishes and what it does not

1. Against real morphology, barrier BPE does not beat standard BPE; the earlier
   positive result was an artefact of scoring against the segmenter that supplied the
   barriers.
2. Alignment is vocabulary-bound: 0.600 F1 at full inventory, 0.981 with known morphs.
3. Vocabulary size, not morphology, drives the model: 642→4,138 tokens is worth
   0.586 bits/char at fixed parameters.
4. A 1,024-piece morph vocabulary can win at 2,000 steps; it loses at 4,000, and at
   4,138 pieces it does not win at all. No robust advantage is claimed.
5. Training on analysable text alone is worse; allomorph clustering by surface
   similarity is not valid allomorphy.
6. The corpus cannot support a clean morphological-generalisation claim: 73% of
   training tokens and 94.5% of unseen tokens are not standard-analysable.
7. The 2,000-step morphology win is not a segmentation-granularity artefact: three
   fertility-matched controls are 0.14–0.38 bits/char worse than BPE where the FST
   vocabulary is 0.34 better, and at 4,000 steps the dictionary-free control beats
   the FST one by 0.15.
8. The structure **is** learnable without the dictionary: an induced unigram-LM
   vocabulary matches FST-derived alignment (0.410 vs 0.410 on the same encoder) and
   stem-conditioned counts predict the final morph 6.5× better than frequency.
9. That induced structure does not improve the model (+0.039 and +0.053 bits/char at
   2,000 and 4,000 steps, both non-significant), and it is not what produced the FST
   vocabulary's transient 2,000-step win — so intrinsic alignment does not predict
   downstream benefit.
10. A model's surprisal marks morph boundaries only at fine granularity (AUC 0.587 at
    642 tokens, 0.500 at 4,138), which ties the representational finding to the
    vocabulary-size result.

11. At ten seeds the granularity controls are significantly *worse* than BPE at
    2,000 steps, and a dictionary-free fertility-matched vocabulary **passes** the
    pre-registered rule at 4,000 steps alongside the E22 hybrid (−0.088, t −4.90), so
    the durable benefit does not require a dictionary.
12. The strict gold rule is conservative but not distorting: relaxation recovers 2.4%
    of the candidate pool, mostly as fragment tolerance rather than legitimate
    variation (E23).
13. A human-authored key now exists (903 rows from eight usable open sources; 469
    Plains Cree rows over 463 words, 2 Swampy, 432 Woods Cree). With 100 words held
    out as development data, the FST scores 0.927 boundary precision / 0.839 recall
    (F1 0.881, exact 0.793) on the 69% of test words it analyses and F1 0.685 when
    the unanalysed rest count as misses; the analysis-choice rule is worth at most
    0.006 F1 (E27). On the 45 test words from sources with no tie to the transducer,
    F1 is 0.932 (95% CI 0.876–0.980). The dictionary-free unigram tokenizer scores
    0.385 F1 (0.359–0.411) against 0.289 for BPE and 0.196 for a random cut — so the
    induced-structure claim survives, but "at parity with BPE" does not
    (E27, `docs/HUMAN_KEY.md` §(d)).

Not established: 14B-scale behaviour (E3 unrun), grammaticality or meaning (no
speaker study), a **speaker-verified** answer key (the human-authored key is from
published sources and no fluent speaker has checked it; no public segmented dataset
exists — see `docs/INDEPENDENT_VALIDATION.md`), and generality beyond this corpus,
model size and training budget.

## 6. Layout

```
research/morphology_research/
├── README.md  LICENSE  LICENSE-DATA.md  CITATION.cff  requirements.txt  Makefile
├── cree_morphology/
│   ├── common/           shared FST and text helpers
│   ├── datasets/         corpus, gold, benchmark and context builders
│   ├── tokenization/     vocabulary and segmentation experiments
│   ├── language_model/   model training and verified-text evaluation
│   ├── evaluation/       benchmark and human-key scoring
│   ├── analysis/         summaries, audits and research-question analysis
│   ├── checks/           release, manifest and consistency checks
│   ├── reporting/        paper figures and tables
│   └── experiments/      e28, e29, e30, e31, e32, reuse, synthetic
├── data/                 corpus, lexicon, FST transducers, gold and derived data
├── results/              result tables, per-seed evaluations and checkpoints
├── docs/                 research notes, preregistrations and reports
├── paper/                generated figures (PDF+PNG), tables.md, tables.tex
├── website/              public site, served by website/serve.py (make site)
├── scripts/              reproduction, release checks and watchdogs
└── tests/                invariant test suite (no training required)
```

## 7. Reproduce

```bash
# everything, ~6-8 h on 64 cores
bash scripts/reproduce_all.sh

# artefacts only, ~15 min
SKIP_MODELS=1 bash scripts/reproduce_all.sh

# verify the released state, ~30 s
bash scripts/check_release.sh
```

Key single commands:

```bash
python cree_morphology/datasets/build_gold_dataset.py          # gold dataset + stats, 6 s
python cree_morphology/tokenization/vocab_budget.py --build        # 1k/4k tokenizers + parameter audit
python cree_morphology/tokenization/vocab_budget.py --intrinsic    # alignment/coverage at each budget
python cree_morphology/analysis/next_steps_summary.py          # pre-registered verdict for E13-E15, E19

python cree_morphology/tokenization/unsupervised_structure.py --induce   # E16-E17e + induced vocabularies
python cree_morphology/tokenization/unsupervised_structure.py --pcf      # E17b paradigm cell filling
python cree_morphology/tokenization/unsupervised_structure.py --probe --arm standard   # E18

python cree_morphology/reporting/make_paper_figures.py          # the paper's six figures
python cree_morphology/reporting/make_paper_tables.py           # tables.md and tables.tex, from results/

python3 website/serve.py                   # the site at 127.0.0.1:4180, clean URLs
```

The site must be opened through `website/serve.py`: it maps `/results` to
`results.html` and redirects the old `.html` addresses, so a plain file server
would answer 404 for every link in the navigation.

## 8. Documentation

| document | contents |
| --- | --- |
| [docs/DIRECTION_CHECK.md](docs/DIRECTION_CHECK.md) | every experiment against the original question |
| [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md) | full synthesis |
| [docs/UNSUPERVISED_STRUCTURE.md](docs/UNSUPERVISED_STRUCTURE.md) | E16–E19: learning the structure without the dictionary |
| [docs/GRANULARITY_CONTROL.md](docs/GRANULARITY_CONTROL.md) | E20: is the 2,000-step morphology win just a finer tokenizer? |
| [docs/THREE_QUESTIONS.md](docs/THREE_QUESTIONS.md) | E21: discover, reuse, benefit — the negative reuse result, unit identity and the compositional decomposition |
| [docs/REUSE_REPAIR.md](docs/REUSE_REPAIR.md) | E22/E22b/E22c: repairing the reuse failure — hybrid morph+BPE fallback (rule-passing at ten seeds), allomorph expansion, tokenizer swap |
| [docs/GOLD_STANDARD.md](docs/GOLD_STANDARD.md) | verification chain, ambiguity, audit sheet |
| [docs/BENCHMARK_AND_EVALUATION.md](docs/BENCHMARK_AND_EVALUATION.md) | instruments B0–B10, chance levels, power |
| [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) | every run, configuration and result (E1–E21) |
| [docs/FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md) | bugs, dead ends, negative results (F1–F28) |
| [docs/ABLATION_STUDIES.md](docs/ABLATION_STUDIES.md) | ablations AB1–AB26 |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | provenance, licences, known defects |
| [docs/REPO_GUIDE.md](docs/REPO_GUIDE.md) | publishing, what not to commit |
| [docs/PAPER_OUTLINE.md](docs/PAPER_OUTLINE.md) | paper plan: abstract draft, section map, claim ledger, reviewer answers, figures and tables |
| [docs/PROGRESS.md](docs/PROGRESS.md) | status of every workstream |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | environment, commands, runtimes |
| [docs/README.md](docs/README.md) | full 26-document index |
