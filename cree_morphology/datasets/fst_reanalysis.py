"""FST-gold re-analysis: real morphology instead of the heuristic segmenter.

Uses the GiellaLT Plains Cree analyser and the generator that emits morpheme
boundaries (`<` for a boundary after a preverb/prefix, `>` before a suffix). The
analysis strings carry lexicon tags of the form `@...@`; those are stripped before
generation and after it, leaving the surface string with boundary markers.

Three questions are answered:

1. Coverage: how many held-out unseen word types, and how many lexicon forms
   absent from training text, receive a real FST analysis? This decides whether the
   corpus's "unseen forms" are verifiable Cree words or spelling variants/noise.
2. Gold agreement: how often does the heuristic prefix/suffix inventory used in E1
   place a boundary where the FST does?
3. E6: boundary precision/recall/F1 of the standard and barrier tokenizers against
   FST gold, replacing the heuristic gold in E1.

    python cree_morphology/datasets/fst_reanalysis.py
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import hfst

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FST = DATA / "fst"
RESULTS = ROOT / "results"
TAG = re.compile(r"@[^@]*@")
CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
# The corpus mixes macron and circumflex conventions; the analyser is built for
# circumflex SRO. The mapping is one character to one character, so boundary
# offsets remain valid for the original string.
NORM = str.maketrans({"ā": "â", "ē": "ê", "ī": "î", "ō": "ô", "ū": "û", "ý": "y"})

sys.path.insert(0, str(ROOT))


def load_words(name: str) -> list[str]:
    out = []
    with (DATA / name).open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out.extend(w for w in (CLEAN.sub("", x).lower() for x in row["text"].split())
                       if len(w) > 1)
    return out


def strip_tags(text: str) -> str:
    return TAG.sub("", text)


class Gold:
    def __init__(self):
        self.analyser = hfst.HfstInputStream(str(FST / "analyser-gt-desc.hfstol")).read()
        self.generator = hfst.HfstInputStream(
            str(FST / "generator-gt-desc.borders.hfstol")).read()
        self.cache: dict[str, str | None] = {}
        self.stats = collections.Counter()

    def __call__(self, word: str) -> str | None:
        if word in self.cache:
            return self.cache[word]
        target = word.translate(NORM)
        result = None
        analyses = self.analyser.lookup(target)
        self.stats["looked_up"] += 1
        if not analyses:
            self.stats["no_analysis"] += 1
        for analysis, _w in analyses[:4]:
            if "Err/" in analysis:
                self.stats["error_analysis_only"] += 1
                continue
            simple = strip_tags(analysis)
            for generated, _g in self.generator.lookup(simple)[:6]:
                marked = strip_tags(generated).replace("<", "|").replace(">", "|")
                # A monomorphemic word is valid gold with no internal boundary.
                if marked.replace("|", "") == target:
                    result = marked
                    self.stats["gold"] += 1
                    break
            if result:
                break
        self.cache[word] = result
        return result


def tokenize(word: str, pieces: set[str], maxlen: int) -> list[str]:
    out, i = [], 0
    while i < len(word):
        for size in range(min(maxlen, len(word) - i), 0, -1):
            cand = word[i:i + size]
            if cand in pieces:
                out.append(cand)
                i += size
                break
        else:
            out.append(word[i])
            i += 1
    return out


def boundaries(pieces: list[str]) -> set[int]:
    out, pos = set(), 0
    for p in pieces:
        pos += len(p)
        out.add(pos)
    out.discard(pos)
    return out


def f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (round(p, 3), round(r, 3), round(2 * p * r / (p + r), 3) if p + r else 0.0)


def main() -> int:
    gold = Gold()
    train_counts = collections.Counter(load_words("lm_train.jsonl"))
    test_counts = collections.Counter(load_words("lm_test.jsonl"))
    lexicon = json.loads((DATA / "lexicon.json").read_text(encoding="utf-8"))
    train_types = set(train_counts)

    print(f"train types {len(train_types):,}; test tokens {sum(test_counts.values()):,}", flush=True)

    # 1. coverage
    test_types = list(test_counts)
    test_gold = {w: gold(w) for w in test_types}
    unseen = [w for w in test_types if w not in train_types]
    unseen_gold = {w: test_gold[w] for w in unseen}
    lex_unseen = [w for w in lexicon if w not in train_types]
    print(f"analysing {len(lex_unseen):,} lexicon forms absent from training text ...", flush=True)
    lex_gold = {w: gold(w) for w in lex_unseen}

    coverage = {
        "test_types": len(test_types),
        "test_types_with_fst_gold": sum(1 for v in test_gold.values() if v),
        "test_tokens_with_fst_gold": sum(c for w, c in test_counts.items() if test_gold.get(w)),
        "unseen_test_types": len(unseen),
        "unseen_test_types_with_fst_gold": sum(1 for v in unseen_gold.values() if v),
        "unseen_test_tokens": sum(c for w, c in test_counts.items() if w not in train_types),
        "unseen_test_tokens_with_fst_gold":
            sum(c for w, c in test_counts.items() if w not in train_types and test_gold.get(w)),
        "lexicon_forms_absent_from_train": len(lex_unseen),
        "lexicon_forms_absent_with_fst_gold": sum(1 for v in lex_gold.values() if v),
        "lookups": gold.stats["looked_up"],
        "refused_error_only": gold.stats["error_analysis_only"],
    }
    print(json.dumps(coverage, indent=1), flush=True)

    # 2. heuristic vs FST agreement on FST-analysable test words
    sys.path.insert(0, str(ROOT))
    from cree_morphology.tokenization.tokenizer_experiment import segment  # heuristic inventory used in E1

    agree = collections.Counter()
    for w in test_types:
        g = test_gold.get(w)
        if not g:
            continue
        heuristic = "|".join(segment(w))
        gb = {i for i, ch in enumerate(g) if ch == "|"}
        hb, pos = set(), 0
        for part in segment(w):
            pos += len(part)
            hb.add(pos)
        hb.discard(pos)
        agree["tp"] += len(gb & hb)
        agree["fp"] += len(hb - gb)
        agree["fn"] += len(gb - hb)
    heuristic = dict(zip(("precision", "recall", "f1"), f1(agree["tp"], agree["fp"], agree["fn"])))

    # 3. tokenizer boundary scores against FST gold
    tokenizers = {}
    per_word: dict[str, list[tuple[int, int, int]]] = {}
    for name in ("standard", "barrier"):
        payload = json.loads((RESULTS / f"merges_{name}.json").read_text())
        pieces = {chr(c) for c in range(97, 123)} | set("âêîôûāēīōū'-")
        for a, b in payload["merges"]:
            pieces.add(a + b)
        maxlen = max(len(p) for p in pieces)
        tp = fp = fn = 0
        rows = []
        for w, c in test_counts.items():
            g = test_gold.get(w)
            if not g:
                continue
            gb = {i for i, ch in enumerate(g) if ch == "|"}
            tb = boundaries(tokenize(w, pieces, maxlen))
            a, b, d = len(gb & tb) * c, len(tb - gb) * c, len(gb - tb) * c
            tp, fp, fn = tp + a, fp + b, fn + d
            rows.append((a, b, d))
        per_word[name] = rows
        p, r, score = f1(tp, fp, fn)
        tokenizers[name] = {"precision": p, "recall": r, "f1": score,
                            "words_scored": sum(1 for w in test_types if test_gold.get(w))}

    # Paired bootstrap over words: is the standard-vs-barrier F1 gap stable at this
    # sample size? Resample words with replacement, recompute both F1s, take the
    # 2.5/97.5 percentiles of the difference.
    import random

    rng = random.Random(29)
    n = len(per_word["standard"])
    diffs = []
    for _ in range(2000):
        idx = [rng.randrange(n) for _ in range(n)]
        scores = {}
        for name in ("standard", "barrier"):
            a = sum(per_word[name][i][0] for i in idx)
            b = sum(per_word[name][i][1] for i in idx)
            d = sum(per_word[name][i][2] for i in idx)
            scores[name] = f1(a, b, d)[2]
        diffs.append(scores["standard"] - scores["barrier"])
    diffs.sort()
    ci = [round(diffs[int(0.025 * len(diffs))], 3), round(diffs[int(0.975 * len(diffs))], 3)]

    out = {
        "fst": "GiellaLT lang-crk analyser-gt-desc + generator-gt-desc.borders",
        "f1_difference_standard_minus_barrier_95ci": ci,
        "f1_difference_positive_share": round(sum(d > 0 for d in diffs) / len(diffs), 3),
        "coverage": coverage,
        "heuristic_vs_fst": heuristic,
        "tokenizers_vs_fst": tokenizers,
        "note": "error-tolerant analyses (+Err/) are rejected; forms with no clean "
                "analysis count as unverifiable, not as non-words",
    }
    (RESULTS / "fst_reanalysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"heuristic_vs_fst": heuristic,
                      "tokenizers_vs_fst": tokenizers}, indent=2))
    print("wrote results/fst_reanalysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
