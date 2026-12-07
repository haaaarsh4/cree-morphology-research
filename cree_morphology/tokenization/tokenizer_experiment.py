"""Tokenizer experiments for the morphology-emergent Cree research programme.

Why this file exists
--------------------
`tools/tokenizer_lab.py` trains a "morpheme-constrained" BPE on strings that
still contain the `|` boundary marker and then *evaluates* both tokenizers on
those same marked strings. The marker is therefore visible at inference, so the
reported boundary recall of 0.999 measures "can the model copy the separator it
was handed", not "does the tokenizer place boundaries where morphology does".
MorphBPE (Asgari et al., Findings of ACL 2026) is explicit that the constraint
applies during merge *training* only; inference is unchanged.

This script fixes that and measures the questions the research actually asks:

  1. With barriers used only while learning merges, and inference on unmarked
     words, does a barrier-constrained BPE place token boundaries on morpheme
     boundaries better than standard BPE at the same vocabulary size?
  2. Does it tokenize *unseen* word forms more compositionally -- with fewer
     tokens, and with pieces that were learned on seen words -- than standard
     BPE?
  3. Does the same surface morpheme get the same token sequence across words
     (morphological consistency), which is the property MorphBPE claims?

It also scores the tokenizer the live pipeline actually uses (Qwen base vs the
Cree-extended tokenizer in the work directory) on the same held-out words, so
the research numbers and the production numbers are comparable.

Gold segmentation is the documented prefix/suffix inventory in
`tools/tokenizer_lab.py`, not the GiellaLT FST. It is a weak gold standard:
boundary scores are evidence about the segmenter as much as the tokenizer. The
GiellaLT FST is the correct instrument and is used by `cree_morphology/datasets/fst_reanalysis.py`
(E6), which retracts this script's boundary conclusion; the numbers here are kept
as a record of the heuristic artefact.

    python cree_morphology/tokenization/tokenizer_experiment.py
    python cree_morphology/tokenization/tokenizer_experiment.py --merges 2000 --train-types 60000

Outputs `results/tokenizer_experiment.json`.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data"
OUT = ROOT / "results"
PREFIXES = ["ekayan","ekan","ekwa","kayk","kayi","meka","nama","namoya","kaki","kik","kita","kici","kisi","osam","wika","wina","ano","api","e","ka","ki","ke","ma","me","ni","pe","ta","wa","wi","na","pa"]
SUFFIXES = ["kopan","kwan","ikow","iski","iwak","iwew","ahk","ehk","ihk","ohk","ak","ik","uk","an","in","on","aw","ew","iw","ow","win","wak","wa","ni","na","ki","ka","si","sk","k","w","a","e","i"]

def segment(word: str) -> list[str]:
    """Greedy surface segmentation; stand-in for a finite-state analyser."""
    w = word
    if len(w) <= 3:
        return [w]
    parts: list[str] = []
    changed = True
    while changed and len(w) > 4:
        changed = False
        for p in PREFIXES:
            if w.startswith(p) and len(w) - len(p) >= 3:
                parts.append(p); w = w[len(p):]; changed = True; break
    suffixes: list[str] = []
    changed = True
    while changed and len(w) > 4:
        changed = False
        for s in SUFFIXES:
            if w.endswith(s) and len(w) - len(s) >= 2:
                suffixes.insert(0, s); w = w[:-len(s)]; changed = True; break
    return parts + [w] + suffixes


BARRIER = "|"
LONG = 10


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def words_of(rows: list[dict]) -> list[str]:
    import re

    clean = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
    out: list[str] = []
    for row in rows:
        for raw in row["text"].split():
            w = clean.sub("", raw).lower()
            if len(w) > 1:
                out.append(w)
    return out


def marked_units(word: str) -> tuple[list[str], list[int]]:
    """Characters with a barrier between morphemes, and the boundary offsets."""
    parts = segment(word)
    if not parts or "".join(parts) != word:
        return list(word), []
    units: list[str] = []
    bounds: list[int] = []
    for i, part in enumerate(parts):
        if i:
            units.append(BARRIER)
            bounds.append(len([u for u in units if u != BARRIER]))
        units.extend(part)
    return units, bounds


# BPE, learned here so the barrier can be a training-only constraint

def learn_bpe(word_counts: collections.Counter, n_merges: int,
              barrier: bool) -> list[tuple[str, str]]:
    seqs: dict[str, list[str]] = {}
    for word in word_counts:
        units, _ = marked_units(word) if barrier else (list(word), [])
        seqs[word] = units

    pair_counts: collections.Counter = collections.Counter()
    # A dict of sets, not lists: a word that gains the same pair twice must be
    # updated once per merge, or the work grows quadratically in merge count.
    pair_words: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for word, seq in seqs.items():
        c = word_counts[word]
        for a, b in zip(seq, seq[1:]):
            if a == BARRIER or b == BARRIER:
                continue
            pair_counts[(a, b)] += c
            pair_words[(a, b)].add(word)

    merges: list[tuple[str, str]] = []
    for _ in range(n_merges):
        if not pair_counts:
            break
        pair, freq = pair_counts.most_common(1)[0]
        if freq < 2:
            break
        merges.append(pair)
        new = pair[0] + pair[1]
        for word in pair_words.pop(pair, []):
            seq = seqs[word]
            c = word_counts[word]
            for a, b in zip(seq, seq[1:]):
                if a == BARRIER or b == BARRIER:
                    continue
                pair_counts[(a, b)] -= c
                if pair_counts[(a, b)] <= 0:
                    del pair_counts[(a, b)]
            merged: list[str] = []
            i = 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                    merged.append(new)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            seqs[word] = merged
            for a, b in zip(merged, merged[1:]):
                if a == BARRIER or b == BARRIER:
                    continue
                pair_counts[(a, b)] += c
                pair_words[(a, b)].add(word)
        if len(merges) % 100 == 0:
            print(f"  merge {len(merges)}: {pair[0]!r}+{pair[1]!r} freq={freq}", flush=True)
    return merges


def encode(word: str, rank: dict[tuple[str, str], int]) -> list[str]:
    """Apply learned merges to an *unmarked* word, lowest rank first."""
    units = list(word)
    while True:
        best_rank, best_at = None, None
        for i in range(len(units) - 1):
            r = rank.get((units[i], units[i + 1]))
            if r is not None and (best_rank is None or r < best_rank):
                best_rank, best_at = r, i
        if best_at is None:
            return units
        units[best_at:best_at + 2] = [units[best_at] + units[best_at + 1]]


def score(encode_fn, test_counts: collections.Counter,
          train_types: set[str], seen_pieces: set[str]) -> dict:
    tok = tot = long_tok = long_words = 0
    tp = fp = fn = 0
    unseen_types = unseen_tok = 0
    unseen_full = 0
    unseen_pieces = unseen_piece_hits = 0
    morphemes: dict[str, list[tuple[str, ...]]] = collections.defaultdict(list)

    for word, count in test_counts.items():
        pieces = encode_fn(word)
        tok += len(pieces) * count
        tot += count
        if len(word) >= LONG:
            long_tok += len(pieces) * count
            long_words += count

        _, gold_bounds = marked_units(word)
        gold = set(gold_bounds)
        found, pos = set(), 0
        for p in pieces:
            pos += len(p)
            if pos < len(word):
                found.add(pos)
        tp += len(gold & found) * count
        fp += len(found - gold) * count
        fn += len(gold - found) * count

        if word not in train_types:
            unseen_types += 1
            unseen_tok += count
            if all(p in seen_pieces for p in pieces):
                unseen_full += 1
            unseen_pieces += len(pieces)
            unseen_piece_hits += sum(1 for p in pieces if p in seen_pieces)

        # consistency: the token sequence covering each gold morpheme
        parts = segment(word)
        if parts and len(parts) > 1:
            at, spans = 0, []
            for part in parts:
                spans.append((at, at + len(part)))
                at += len(part)
            covered, cursor = [], 0
            for span in spans:
                take, start = [], cursor
                while cursor < len(pieces) and start < span[1]:
                    take.append(pieces[cursor])
                    start += len(pieces[cursor])
                    cursor += 1
                covered.append(tuple(take))
            for part, seq in zip(parts, covered):
                morphemes[part].append(seq)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    consist = []
    for part, seqs in morphemes.items():
        if len(seqs) >= 5:
            modal = collections.Counter(seqs).most_common(1)[0][1]
            consist.append(modal / len(seqs))
    return {
        "fertility": round(tok / tot, 3),
        "long_word_fertility": round(long_tok / max(1, long_words), 3),
        "boundary_precision": round(precision, 3),
        "boundary_recall": round(recall, 3),
        "boundary_f1": round(f1, 3),
        "morpheme_consistency": round(sum(consist) / len(consist), 3) if consist else 0.0,
        "morpheme_types_scored": len(consist),
        "unseen_form_fertility": round(unseen_pieces / max(1, unseen_tok), 3),
        "unseen_tokens_reusing_seen_pieces": round(unseen_piece_hits / max(1, unseen_pieces), 3),
        "unseen_types_fully_covered_by_seen_pieces": round(unseen_full / max(1, unseen_types), 3),
    }


def composition_report(test_counts: collections.Counter, train_types: set[str],
                       lexicon: dict, seed: int = 17) -> dict:
    """Classify unseen test forms by whether their stem/suffix material is seen.

    This is an orthographic proxy, not morphology: a shared 6-character prefix
    is not proof of a shared stem. It is reported because it is measurable, and
    labelled as a proxy everywhere it is used.
    """
    def prefixes(pool: set[str], n: int) -> set[str]:
        return {w[:n] for w in pool if len(w) >= n}

    def suffixes(pool: set[str], n: int) -> set[str]:
        return {w[-n:] for w in pool if len(w) >= n}

    import random

    rng = random.Random(seed)
    pre6, suf4 = prefixes(train_types, 6), suffixes(train_types, 4)
    suf3 = suffixes(train_types, 3)

    def bucket(word: str) -> str:
        stem = word[:6] in pre6
        suffix = word[-4:] in suf4 or word[-3:] in suf3
        return ("stem_and_suffix_seen" if stem and suffix else
                "suffix_seen_stem_new" if suffix else
                "stem_seen_suffix_new" if stem else "neither_seen")

    buckets = collections.Counter()
    types = collections.Counter()
    null_buckets = collections.Counter()
    for word, count in test_counts.items():
        if word in train_types:
            continue
        types[word] += count
        buckets[bucket(word)] += count
        # Control: the same letters in a random order. Character inventory and
        # length are held fixed; only the order that makes morphology possible
        # is destroyed. If the real rate does not beat this, the proxy measures
        # alphabet overlap rather than composition.
        for _ in range(3):
            chars = list(word)
            rng.shuffle(chars)
            null_buckets[bucket("".join(chars))] += count / 3
    total = sum(types.values())
    return {
        "null_control": "letters shuffled within each unseen word",
        "null_unseen_token_share": {
            k: round(v / max(1, total), 3) for k, v in null_buckets.most_common()
        },
        "unseen_test_tokens": total,
        "unseen_test_types": len(types),
        "unseen_token_share": {
            k: round(v / max(1, total), 3) for k, v in buckets.most_common()
        },
        "lexicon_forms": len(lexicon),
        "lexicon_forms_absent_from_train_text":
            sum(1 for w in lexicon if w not in train_types),
        "test_types_in_lexicon": sum(1 for w in types if w in lexicon),
        "test_types_absent_from_lexicon": sum(1 for w in types if w not in lexicon),
    }


def production_tokenizers(test_counts: collections.Counter, train_types: set[str],
                          train_learning: collections.Counter,
                          test_texts: list[str]) -> dict:
    try:
        from transformers import AutoTokenizer
    except Exception as exc:  # pragma: no cover
        return {"skipped": f"transformers unavailable: {exc}"}

    out: dict = {}
    for name, path in (("qwen_base", WORK / "base_tokenizer"),
                       ("cree_extended", WORK / "tokenizer")):
        if not path.exists():
            out[name] = {"skipped": "external tokenizer directory not present in the standalone project"}
            continue
        tok = AutoTokenizer.from_pretrained(str(path))
        pieces_cache: dict[str, list[str]] = {}

        def encode_fn(word: str, tok=tok, cache=pieces_cache) -> list[str]:
            if word not in cache:
                enc = tok(word, add_special_tokens=False, return_offsets_mapping=True)
                ids, offsets = enc["input_ids"], enc["offset_mapping"]
                pieces, pos = [], 0
                for _, (_, end) in zip(ids, offsets):
                    pieces.append(word[pos:end])
                    pos = end
                if pos < len(word):          # byte-level pieces with no clean span
                    pieces.append(word[pos:])
                cache[word] = pieces
            return cache[word]

        # fertility must be counted in ids, not in reconstructed spans
        tok_count = 0
        tot = 0
        for word, count in test_counts.items():
            tok_count += len(tok(word, add_special_tokens=False)["input_ids"]) * count
            tot += count
        seen_pieces = set(p for w in train_learning for p in encode_fn(w))
        res = score(encode_fn, test_counts, train_types, seen_pieces)
        res["fertility"] = round(tok_count / tot, 3)
        res["seen_pieces"] = len(seen_pieces)
        # Sentence-level fertility is the number the pipeline audit reports; it
        # differs from per-word fertility because of the leading-space marker.
        words = tk = 0
        for text in test_texts[:2000]:
            words += len(text.split())
            tk += len(tok(text, add_special_tokens=False)["input_ids"])
        res["sentence_fertility"] = round(tk / max(1, words), 3)
        out[name] = res
    return out



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merges", type=int, default=1500)
    ap.add_argument("--train-types", type=int, default=60000)
    args = ap.parse_args()

    if not (WORK / "lm_train.jsonl").exists():
        raise SystemExit(f"missing {WORK/'lm_train.jsonl'}; build the corpus first")

    print("reading splits ...", flush=True)
    train_words = words_of(read_rows(WORK / "lm_train.jsonl"))
    test_words = words_of(read_rows(WORK / "lm_test.jsonl"))
    train_counts = collections.Counter(train_words)
    test_counts = collections.Counter(test_words)
    train_types = set(train_counts)

    # Merge learning uses the most frequent types; the cap is documented and
    # identical for every tokenizer, so the comparison is fair.
    learning = collections.Counter({
        w: c for w, c in train_counts.most_common(args.train_types) if len(w) <= 24
    })
    print(f"train tokens={len(train_words):,} types={len(train_types):,} "
          f"learning types={len(learning):,}; test tokens={len(test_words):,} "
          f"types={len(test_counts):,} unseen types={len(set(test_counts)-train_types):,}",
          flush=True)

    results: dict = {"config": {"merges": args.merges, "learning_types": len(learning),
                                "barrier": "training only; inference on unmarked words",
                                "gold": "heuristic prefix/suffix inventory (not the FST)"}}

    # character baseline: fertility is average length, no boundaries placed
    chars = sum(len(w) * c for w, c in test_counts.items())
    results["character"] = {
        "fertility": round(chars / sum(test_counts.values()), 3),
        "long_word_fertility": round(
            sum(len(w) * c for w, c in test_counts.items() if len(w) >= LONG)
            / max(1, sum(c for w, c in test_counts.items() if len(w) >= LONG)), 3),
        "boundary_precision": 0.0, "boundary_recall": 0.0, "boundary_f1": 0.0,
        "note": "no internal boundaries by construction",
    }

    for name, barrier in (("bpe_standard", False), ("bpe_barrier", True)):
        print(f"learning {name} ({args.merges} merges) ...", flush=True)
        merges = learn_bpe(learning, args.merges, barrier=barrier)
        rank = {pair: i for i, pair in enumerate(merges)}
        print(f"  learned {len(merges)} merges", flush=True)
        seen_pieces = {p for w in learning for p in encode(w, rank)}
        res = score(lambda w, r=rank: encode(w, r), test_counts, train_types, seen_pieces)
        res["merges_learned"] = len(merges)
        res["seen_pieces"] = len(seen_pieces)
        results[name] = res

    test_texts = [r["text"] for r in read_rows(WORK / "lm_test.jsonl")]
    results["pipeline_tokenizers"] = production_tokenizers(
        test_counts, train_types, learning, test_texts)

    lexicon = json.loads((WORK / "lexicon.json").read_text(encoding="utf-8"))
    results["composition"] = composition_report(test_counts, train_types, lexicon)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tokenizer_experiment.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n== results (held-out test word tokens) ==")
    rows = [(k, v) for k, v in results.items() if isinstance(v, dict) and "fertility" in v]
    rows += [(f"  {k}", v) for k, v in results["pipeline_tokenizers"].items()
             if isinstance(v, dict) and "fertility" in v]
    head = ("tokenizer", "fert", "long", "P", "R", "F1", "consist", "unseenF", "reuse")
    print("{:20s} {:>6s} {:>6s} {:>5s} {:>5s} {:>5s} {:>8s} {:>8s} {:>6s}".format(*head))
    for name, v in rows:
        print("{:20s} {:6.2f} {:6.2f} {:5.2f} {:5.2f} {:5.2f} {:8s} {:8s} {:6s}".format(
            name, v["fertility"], v["long_word_fertility"],
            v["boundary_precision"], v["boundary_recall"], v["boundary_f1"],
            f"{v['morpheme_consistency']:.2f}" if "morpheme_consistency" in v else "-",
            f"{v.get('unseen_form_fertility', 0):.2f}" if "unseen_form_fertility" in v else "-",
            f"{v.get('unseen_tokens_reusing_seen_pieces', 0):.2f}"
            if "unseen_tokens_reusing_seen_pieces" in v else "-"))
    print("\nwrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
