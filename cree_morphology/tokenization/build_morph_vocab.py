"""Build morphology-derived tokenizers and calibrate boundary alignment.

Three tokenizers are built here, all at the same 642-token vocabulary as the E9
arms (600 non-character pieces + 38 characters + 4 specials):

* `morphvocab` - the 600 most frequent *morpheme surfaces* from the FST analysis of
  training types. Encoding is greedy longest-match, so no FST is needed at
  inference; this is a deployable method.
* `fstseg` - same vocabulary, but segmentation comes from the FST analysis of the
  word when one exists (falling back to longest-match inside an unknown morph).
  This is an *upper bound*, not a deployable method: it isolates how much of the
  alignment loss is the vocabulary versus the encoder.
* `fstbarrier` - ordinary BPE with 600 merges, but merges are blocked at *real* FST
  boundaries instead of the heuristic prefix/suffix inventory. This is the
  experiment the archive identified as the key missing counterfactual: was the
  barrier result a failure of the method or of the gold standard?

It also scores every tokenizer against FST gold on the 1,578-item unseen-form
benchmark and on training types, and reports three chance baselines so that an F1
of 0.13 can be interpreted instead of merely quoted.

    python cree_morphology/tokenization/build_morph_vocab.py
"""
from __future__ import annotations

import collections
import gzip
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cree_morphology.common.fst_index import (CHARS, DATA, RESULTS, FSTIndex, boundaries, boundary_offsets,  # noqa: E402
                       prf, tokenize, words_of)

N_PIECES = 600
_N: FSTIndex | None = None


def _init() -> None:
    global _N
    _N = FSTIndex()


def _run_chunk(chunk: list[str]) -> list[dict | None]:
    assert _N is not None
    return [_N.analyse(w) for w in chunk]


def analyse_many(words: list[str], workers: int = 8) -> dict[str, dict | None]:
    n = max(1, min(workers, len(words) or 1))
    size = (len(words) + n - 1) // n
    chunks = [words[i * size:(i + 1) * size] for i in range(n)]
    with mp.Pool(n, initializer=_init) as pool:
        parts = pool.map(_run_chunk, chunks)
    out = {}
    for chunk, part in zip(chunks, parts):
        out.update(zip(chunk, part))
    return out


def load_train_gold() -> dict[str, dict]:
    out = {}
    with gzip.open(RESULTS / "train_type_gold.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[row["word"]] = row
    return out


def pieces_of(merges: list[list[str]]) -> set[str]:
    pieces = set(CHARS)
    for a, b in merges:
        pieces.add(a + b)
    return pieces


def as_merges(pieces: list[str]) -> list[list[str]]:
    """Encode an arbitrary piece list in the (left, right) format the LM code reads."""
    return [[p[:-1], p[-1]] for p in pieces if len(p) > 1]


def score(words: list[tuple[str, int]], gold: dict[str, dict | None], pieces: set[str],
          mode: str = "longest", ids=None, seed: int = 13) -> dict:
    """Boundary precision/recall/F1 against FST gold.

    mode: `longest` (tokenizer behaviour), `oracle` (gold morph edges), `random_count`
    (same number of boundaries as gold, uniformly placed), `random_p` (each interior
    position with the corpus-average probability), `stride:N`.
    """
    maxlen = max(len(p) for p in pieces) if mode == "longest" else 0
    rng = random.Random(seed)
    tp = fp = fn = 0
    rows = []
    skipped = 0
    for word, count in words:
        g = gold.get(word)
        if not g:
            skipped += 1
            continue
        gb = boundary_offsets(g["segmented"])
        interior = list(range(1, len(word)))
        if mode == "longest":
            tb = boundaries(tokenize(word, pieces, maxlen))
        elif mode == "oracle":
            tb = set(gb)
        elif mode == "random_count":
            k = min(len(gb), len(interior))
            tb = set(rng.sample(interior, k)) if k else set()
        elif mode == "random_p":
            p = 0.20
            tb = {i for i in interior if rng.random() < p}
        elif mode.startswith("stride:"):
            s = int(mode.split(":")[1])
            tb = set(range(s, len(word), s))
        else:
            raise ValueError(mode)
        a, b, d = len(gb & tb) * count, len(tb - gb) * count, len(gb - tb) * count
        tp, fp, fn = tp + a, fp + b, fn + d
        rows.append((a, b, d))
    out = prf(tp, fp, fn)
    out.update({"words": len(rows), "skipped_no_gold": skipped,
                "gold_boundaries": tp + fn, "predicted_boundaries": tp + fp})
    out["_rows"] = rows
    return out


def bootstrap(a_rows, b_rows, n_boot: int = 2000, seed: int = 29) -> dict:
    rng = random.Random(seed)
    n = len(a_rows)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = [sum(a_rows[i][j] for i in idx) for j in range(3)]
        sb = [sum(b_rows[i][j] for i in idx) for j in range(3)]
        diffs.append(prf(*sa)["f1"] - prf(*sb)["f1"])
    diffs.sort()
    return {"mean": round(sum(diffs) / len(diffs), 3),
            "ci95": [round(diffs[int(0.025 * n_boot)], 3),
                     round(diffs[int(0.975 * n_boot)], 3)],
            "share_positive": round(sum(d > 0 for d in diffs) / len(diffs), 3)}


def strip(rows: dict) -> dict:
    return {k: v for k, v in rows.items() if k != "_rows"}


def main() -> int:
    train_gold = load_train_gold()
    morph_counts = json.loads((RESULTS / "train_morph_counts.json").read_text())
    print(f"training types with gold: {len(train_gold):,}; "
          f"morph surfaces: {len(morph_counts):,}", flush=True)

    vocab = [m["morph"] for m in morph_counts
             if len(m["morph"]) > 1 and m["morph"].strip()][:N_PIECES]
    vocab = list(dict.fromkeys(vocab))
    merges_morph = as_merges(vocab)
    (RESULTS / "merges_morphvocab.json").write_text(json.dumps({
        "merges": merges_morph, "requested": N_PIECES, "realised": len(merges_morph),
        "source": "600 most frequent FST morpheme surfaces of training types"}))
    # fstseg reads the identical vocabulary; only the encoder differs.
    (RESULTS / "merges_fstseg.json").write_text(json.dumps({
        "merges": merges_morph, "requested": N_PIECES, "realised": len(merges_morph),
        "source": "same vocabulary as morphvocab; FST segmentation at inference"}))
    (RESULTS / "morph_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    print(f"morphvocab: {len(vocab)} pieces, mean length "
          f"{sum(map(len, vocab))/max(1,len(vocab)):.2f}", flush=True)

    from cree_morphology.language_model.cree_lm_experiment import learn_bpe, segment  # noqa: E402

    counts = collections.Counter()
    with (DATA / "lm_train.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            counts.update(words_of(json.loads(line)["text"]))
    learning = collections.Counter(dict(counts.most_common(30_000)))

    def fst_segmenter(word: str) -> list[str]:
        g = train_gold.get(word)
        if g:
            return [m for m in g["segmented"].split("|") if m]
        return segment(word)

    fst_gold_share = sum(1 for w in learning if w in train_gold) / max(1, len(learning))
    merges_fstb = learn_bpe(learning, 600, barrier=True, segmenter=fst_segmenter)
    (RESULTS / "merges_fstbarrier.json").write_text(json.dumps({
        "merges": merges_fstb, "requested": 600, "realised": len(merges_fstb),
        "source": "BPE, merges blocked at real FST boundaries where verified",
        "learning_types_with_fst_gold": round(fst_gold_share, 4)}))
    print(f"fstbarrier: {len(merges_fstb)} merges "
          f"(gold on {fst_gold_share:.1%} of learning types)", flush=True)

    bench = [json.loads(l) for l in
             (RESULTS / "unseen_form_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    bench_words = [(b["word"], 1) for b in bench]
    bench_gold = {b["word"]: {"segmented": b["segmented"]} for b in bench}

    train_words = [(w, g["count"]) for w, g in train_gold.items()]
    test_types = []
    with (DATA / "lm_test.jsonl").open(encoding="utf-8") as fh:
        c = collections.Counter()
        for line in fh:
            c.update(words_of(json.loads(line)["text"]))
    test_types = list(c.items())
    print(f"analysing {len(test_types):,} held-out types ...", flush=True)
    test_gold = analyse_many([w for w, _ in test_types])
    test_n = sum(1 for v in test_gold.values() if v)
    print(f"  {test_n:,} verified", flush=True)

    tokenizers = {}
    for name in ("standard", "barrier", "fstbarrier"):
        payload = json.loads((RESULTS / f"merges_{name}.json").read_text())
        tokenizers[name] = pieces_of(payload["merges"])
    tokenizers["morphvocab"] = pieces_of(merges_morph)

    report = {"vocab_size_target": 642, "chance_baselines": {}, "benchmark": {},
              "heldout_text": {}, "train_in_sample": {}, "morph_coverage": {}}
    for mode in ("random_count", "random_p", "stride:3", "stride:4", "stride:5"):
        report["chance_baselines"][mode] = strip(
            score(bench_words, bench_gold, set(CHARS), mode))

    rows = {}
    for name, pieces in tokenizers.items():
        rows[name] = score(bench_words, bench_gold, pieces)
        report["benchmark"][name] = strip(rows[name])
        report["heldout_text"][name] = strip(score(test_types, test_gold, pieces))
        report["train_in_sample"][name] = strip(score(train_words, train_gold, pieces))
    report["benchmark"]["fstseg_oracle"] = strip(
        score(bench_words, bench_gold, set(CHARS), "oracle"))
    # Upper bound on what a *morphological* vocabulary could buy if the budget were
    # not capped at 642 tokens: every morph surface seen in training.
    full_vocab = {m["morph"] for m in morph_counts if m["morph"].strip()} | set(CHARS)
    report["benchmark"]["morphvocab_full"] = strip(
        score(bench_words, bench_gold, full_vocab))
    report["full_morph_vocabulary"] = len(full_vocab)

    # How much of the alignment ceiling is vocabulary coverage rather than skill?
    known = 0
    all_known = 0
    covered = collections.Counter()
    for b in bench:
        morphs = [m for m in b["segmented"].split("|") if m]
        hit = [m for m in morphs if m in tokenizers["morphvocab"] or len(m) == 1]
        covered["morphs"] += len(morphs)
        covered["known"] += len(hit)
        known += len(hit)
        all_known += int(len(hit) == len(morphs))
    # Benchmark items whose morphs are all in the vocabulary: alignment should be
    # near-perfect if the encoder is doing its job, so the gap isolates the encoder.
    subset = [b for b in bench
              if all(m in tokenizers["morphvocab"] or len(m) == 1
                     for m in b["segmented"].split("|") if m)]
    sub_gold = {b["word"]: {"segmented": b["segmented"]} for b in subset}
    report["morph_coverage"] = {
        "benchmark_morphs": covered["morphs"],
        "morphs_in_vocabulary": covered["known"],
        "morph_share_in_vocabulary": round(covered["known"] / max(1, covered["morphs"]), 3),
        "items_all_morphs_known": all_known,
        "items": len(bench),
        "f1_morphvocab_all_morphs_known": strip(score(
            [(b["word"], 1) for b in subset], sub_gold, tokenizers["morphvocab"])),
        "f1_fstseg_all_morphs_known": report["benchmark"]["fstseg_oracle"],
    }

    report["bootstrap_vs_baseline"] = {
        "morphvocab_minus_standard": bootstrap(rows["morphvocab"]["_rows"],
                                               rows["standard"]["_rows"]),
        "morphvocab_minus_barrier": bootstrap(rows["morphvocab"]["_rows"],
                                              rows["barrier"]["_rows"]),
        "fstbarrier_minus_barrier": bootstrap(rows["fstbarrier"]["_rows"],
                                              rows["barrier"]["_rows"]),
        "standard_minus_barrier": bootstrap(rows["standard"]["_rows"],
                                            rows["barrier"]["_rows"]),
        "fstbarrier_minus_standard": bootstrap(rows["fstbarrier"]["_rows"],
                                               rows["standard"]["_rows"]),
        "morphvocab_full_minus_standard": bootstrap(
            score(bench_words, bench_gold, full_vocab)["_rows"], rows["standard"]["_rows"]),
    }
    report["note"] = ("F1 is weighted by corpus token count on held-out text and "
                      "unweighted on benchmark items (each item counts once). "
                      "fstseg_oracle is an upper bound that uses the FST at inference.")
    (RESULTS / "intrinsic_alignment.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items()
                      if k in ("benchmark", "chance_baselines", "morph_coverage",
                               "bootstrap_vs_baseline")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
