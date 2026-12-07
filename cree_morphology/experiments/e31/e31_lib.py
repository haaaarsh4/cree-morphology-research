"""E31: shared machinery: splits, arms, windows.

Everything E31 measures goes through this module so that every arm sees the same
text, the same split and the same decoder.  Three rules are enforced here:

1. **One decoder for every payload arm.** E28's frozen `bpe` decodes by greedy
   longest match over its 1,024 pieces, *not* by applying merge ranks: merge-order
   decoding disagrees with it on 5,169 of 20,833 sampled words (24.8 %), measured
   before the freeze.  A baseline that decoded by merges would differ from the
   reference in its decoder as well as in the thing it is meant to vary, so
   `bpe_dropout` and `morph_bpe` use the same greedy decoder and differ only in
   their vocabulary or their sampling.  At alpha = 0 the dropout arm is
   bit-identical to `bpe`; `tests/test_e31.py` asserts it.
2. **No unit is ever dropped.** `windows()` cuts a unit stream into overlapping
   windows of at most 128, stride 127, so every unit is a target exactly once and
   the sum of scored characters equals `chars[1:]`.  E30 truncated at 128 and so
   scored 83.2 % of SAMDS's units against 92.8 % of BPE's (prereg §C).
3. **The key is scoring-only.** Nothing in this module reads it except
   `key_folds`/`key_gold`, which exist for evaluation.

Streams (`grid`, `recomb`, `stemhold`) are E29's, unchanged, so the secondary
endpoints stay comparable with E29/E30 even though the primary test set is not.
"""
from __future__ import annotations

import collections
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e28.e28_tok import greedy, load_payload, segment  # noqa: E402
import cree_morphology.experiments.e30.e30_samds as SAMDS  # noqa: E402
import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results"
KEY = DATA / "human_key" / "cree_splits_v1.csv"
CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
BOS, EOS, PAD, SPACE = "<s>", "</s>", "<p>", "▁"
CTX = 128
DEV_SIZE, DEV_SEED = 2_000, 29
FOLDS, FOLD_SEED = 5, 31
ALPHA_DROPOUT = 0.1
ALPHA_SAMPLE = 0.1

ARMS = ("bpe", "unigram", "morfessor", "samds", "bpe_dropout",
        "unigram_sample", "morph_bpe")
ABLATIONS = ("samds_no_slot", "samds_no_mdl")
ALL_ARMS = ARMS + ABLATIONS

PAYLOADS = {
    "bpe": RES / "e28_tokenizers" / "bpe.json",
    "unigram": RES / "e28_tokenizers" / "unigram.json",
    "morfessor": RES / "e28_tokenizers" / "morfessor.json",
    "samds": RES / "e30_tokenizers" / "samds.json",
    "bpe_dropout": RES / "e28_tokenizers" / "bpe.json",
    "unigram_sample": RES / "e28_tokenizers" / "unigram.json",
    "morph_bpe": RES / "e31_tokenizers" / "morph_bpe.json",
    "samds_no_slot": RES / "e31_tokenizers" / "samds_no_slot.json",
    "samds_no_mdl": RES / "e31_tokenizers" / "samds_no_mdl.json",
}


def words_of(text: str) -> list[str]:
    ws = [CLEAN.sub("", raw).lower() for raw in text.split()]
    return [w for w in ws if len(w) > 1]


def read_lm(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            ws = words_of(d["text"])
            if ws:
                out.append({"words": ws, "doc_id": d.get("doc_id")})
    return out


def dev_indices(n: int) -> set[int]:
    return set(random.Random(DEV_SEED).sample(range(n), min(DEV_SIZE, n)))


def build_docsplit() -> dict:
    """Document-disjoint train/test.  Shared documents stay in train."""
    train = read_lm(DATA / "lm_train.jsonl")
    test = read_lm(DATA / "lm_test.jsonl")
    train_docs = {d["doc_id"] for d in train}
    kept = [d for d in test if d["doc_id"] not in train_docs]
    dropped = [d for d in test if d["doc_id"] in train_docs]

    kept_text = {" ".join(d["words"]) for d in kept}
    train_text = {" ".join(d["words"]) for d in train}
    audit = {
        "train_sentences": len(train),
        "train_docs": len(train_docs),
        "test_sentences": len(test),
        "test_docs": len({d["doc_id"] for d in test}),
        "removed_test_sentences": len(dropped),
        "removed_test_docs": len({d["doc_id"] for d in dropped}),
        "kept_test_sentences": len(kept),
        "kept_test_docs": len({d["doc_id"] for d in kept}),
        "docs_in_both_after_split": len(train_docs & {d["doc_id"] for d in kept}),
        "exact_duplicates_after_split": sum(1 for d in kept
                                           if " ".join(d["words"]) in train_text),
        "test_chars": sum(len(w) for d in kept for w in d["words"]),
    }
    assert audit["docs_in_both_after_split"] == 0
    return {"train": train, "test": kept, "audit": audit,
            "test_text": kept_text}


def streams() -> dict:
    """E29's stream definitions, over the unchanged training corpus."""
    train = read_lm(DATA / "lm_train.jsonl")
    sents = [d["words"] for d in train]
    drop = dev_indices(len(sents))
    grid = [s for i, s in enumerate(sents) if i not in drop]
    pairs = S.pair_rows(S.load_key())
    out = {"grid": grid, "full": sents,
           "dev": [sents[i] for i in sorted(drop)]}
    for name, held in (("recomb", {p["word"] for p in S.build_recomb(pairs)["test"]}),
                       ("stemhold", {p["word"] for p in S.build_stemhold(pairs)["test"]})):
        out[name] = [s for s in sents if not (set(s) & held)]
        out[name + "_words"] = sorted(held)
    return out


def old_test_sentences() -> list[list[str]]:
    """E30's `lm_test` exactly as E30 scored it - the bridge row only."""
    return [d["words"] for d in read_lm(DATA / "lm_test.jsonl")]


# Key folds and gold, used for scoring only.
def key_rows() -> list[dict]:
    return S.load_key()


def key_gold() -> dict[str, set[int]]:
    """word -> boundary offsets, first row per word wins (as E29/E30).

    Six key words carry more than one printed analysis (469 rows, 463 words);
    E29/E30 scored the first row, and E31 keeps that choice so the F1 numbers
    stay comparable.  The alternative - unioning the analyses - would silently
    change six words' gold.
    """
    out: dict[str, set[int]] = {}
    for r in key_rows():
        w, split = r["word"], r["split"]
        if w in out:
            continue
        pos, gold = 0, set()
        for part in [x for x in split.split("|") if x][:-1]:
            pos += len(part)
            gold.add(pos)
        out[w] = gold
    return out


def key_folds(n: int = FOLDS, seed: int = FOLD_SEED) -> list[list[str]]:
    """5 folds grouped by key stem, so no stem straddles two folds."""
    # Fold assignment is at word level, on each word's first-row analysis: six
    # words have two analyses, and grouping by row would put one word in two
    # folds and split a single stem across folds.
    first: dict[str, str] = {}
    for p in S.pair_rows(key_rows()):
        first.setdefault(p["word"], p["stem"])
    by_stem: dict[str, set[str]] = collections.defaultdict(set)
    for w, stem in first.items():
        by_stem[stem].add(w)
    # Balance by word count, largest stem group first, ties broken by stem name.
    # Sizes cannot differ by exactly one while whole stems move together, so the
    # registered rule is "greedy balance" and the achieved spread is reported.
    groups = sorted(by_stem.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    rng = random.Random(seed)
    order = groups[:]
    rng.shuffle(order)
    order.sort(key=lambda kv: -len(kv[1]))
    folds: list[list[str]] = [[] for _ in range(n)]
    loads = [0] * n
    for _stem, words in order:
        j = min(range(n), key=lambda i: (loads[i], i))
        folds[j].extend(sorted(words))
        loads[j] += len(words)
    built = [w for f in folds for w in f]
    assert len(built) == len(set(built)) == len(first), (len(built), len(first))
    return folds


def fold_of() -> dict[str, int]:
    return {w: i for i, f in enumerate(key_folds()) for w in f}


def greedy_dropout(word: str, pieces: set[str], alpha: float,
                   rng: random.Random, maxlen: int = 10) -> list[str]:
    """Greedy longest match, with the longest candidate refused with prob alpha.

    This is the piece-level analogue of BPE-Dropout (Provilkov et al., 2020):
    their rule drops merges, and E28's frozen tokenizer stores pieces rather than
    merge ranks and decodes greedily, so dropping the greedy choice is the one
    formulation that leaves the decoder identical at alpha = 0.
    """
    out, i = [], 0
    while i < len(word):
        cands = [n for n in range(min(maxlen, len(word) - i), 0, -1)
                 if word[i:i + n] in pieces]
        pick = 1
        for n in cands:
            if n == cands[-1] or alpha <= 0.0 or rng.random() >= alpha:
                pick = n
                break
        out.append(word[i:i + pick])
        i += pick
    return out


def sample_unigram(word: str, logp: dict[str, float], alpha: float,
                   rng: random.Random, maxlen: int = 10) -> list[str]:
    """Kudo (2018) subword sampling: p(segmentation) ∝ exp(alpha · Σ log p)."""
    n = len(word)
    if n == 0:
        return []
    fwd = [-math.inf] * (n + 1)
    back: list[list[tuple[int, str, float]]] = [[] for _ in range(n + 1)]
    fwd[0] = 0.0
    for i in range(n):
        if fwd[i] == -math.inf:
            continue
        for k in range(1, min(maxlen, n - i) + 1):
            p = word[i:i + k]
            lp = logp.get(p)
            if lp is None:
                continue
            val = fwd[i] + alpha * lp
            if val > fwd[i + k]:
                fwd[i + k] = val
            back[i + k].append((i, p, val))
    if fwd[n] == -math.inf:
        return list(word)
    out: list[str] = []
    j = n
    while j > 0:
        cands = back[j]
        weights = [math.exp(v - fwd[j]) for _i, _p, v in cands]
        tot = sum(weights)
        r = rng.random() * tot
        acc = 0.0
        for (i, p, _v), wgt in zip(cands, weights):
            acc += wgt
            if r <= acc:
                out.append(p)
                j = i
                break
        else:                                    # floating point: take the last
            i, p, _v = cands[-1]
            out.append(p)
            j = i
    return out[::-1]


class Tok:
    """One E31 arm.  `sample=True` is only ever used during training."""

    def __init__(self, arm: str, rng: random.Random | None = None):
        if arm not in ALL_ARMS:
            raise SystemExit(f"unknown E31 arm {arm}")
        self.arm = arm
        path = PAYLOADS[arm]
        if not path.exists():
            raise SystemExit(f"missing payload for {arm}: {path}")
        self.payload = load_payload(path)
        pieces = list(self.payload["pieces"])
        if len(pieces) != 1024 or len(set(pieces)) != 1024:
            raise SystemExit(f"{arm}: expected 1024 distinct pieces, got {len(pieces)}")
        self.pieces_set = set(pieces)
        self.logp = self.payload.get("logp") or {}
        self.rng = rng or random.Random(0)
        # Attributes, not methods: e29_ngram/e29_run read `tok.vocab` and
        # `tok.index` directly, and E31 reuses their scoring path unchanged.
        self.vocab = [BOS, EOS, PAD, SPACE] + sorted(self.pieces_set)
        self.index = {p: i for i, p in enumerate(self.vocab)}

    # Segmentation
    def pieces(self, word: str, sample: bool = False) -> list[str]:
        if self.arm == "samds_no_slot" or self.arm == "samds_no_mdl" \
                or self.arm == "samds" or self.payload.get("kind") == "samds":
            return SAMDS.encode_word(word, self.payload)
        if self.arm == "unigram":
            return list(segment(word, self.payload))
        if self.arm == "unigram_sample" and sample:
            return sample_unigram(word, self.logp, ALPHA_SAMPLE, self.rng)
        if self.arm == "bpe_dropout" and sample:
            return greedy_dropout(word, self.pieces_set, ALPHA_DROPOUT, self.rng)
        if self.payload.get("kind") == "morph_bpe":
            # Same decoder as every payload arm; only the vocabulary differs.
            return greedy(word, self.pieces_set)
        return segment(word, self.payload)

    # Encoding
    def encode(self, words, sample: bool = False,
               index: dict[str, int] | None = None) -> tuple[list[int], list[int]]:
        idx = index or self.index
        ids, chars = [idx[BOS]], [0]
        for w in words:
            ids.append(idx[SPACE])
            chars.append(1)
            for p in self.pieces(w, sample=sample):
                ids.append(idx.get(p, idx[SPACE]))
                chars.append(len(p))
        ids.append(idx[EOS])
        chars.append(0)
        return ids, chars

    def encode_word_seq(self, words) -> tuple[list[int], list[int]]:
        """Word stream with no BOS/EOS: what the counting LM is fitted on."""
        idx = self.index
        ids, chars = [], []
        for w in words:
            ids.append(idx[SPACE])
            chars.append(1)
            for p in self.pieces(w):
                ids.append(idx.get(p, idx[SPACE]))
                chars.append(len(p))
        return ids, chars

    def encode_word(self, word) -> tuple[list[int], list[int]]:
        idx = self.index
        ids, chars = [idx[SPACE]], [1]
        for p in self.pieces(word):
            ids.append(idx.get(p, idx[SPACE]))
            chars.append(len(p))
        return ids, chars


# Windows: every unit is a target exactly once.
def windows(ids: list[int], chars: list[int], ctx: int = CTX):
    """Overlapping windows, stride ctx-1, so every unit is a target once."""
    out = []
    step = ctx - 1
    start = 0
    n = len(ids)
    while start < n - 1:
        end = min(start + ctx, n)
        out.append((ids[start:end], chars[start:end]))
        if end >= n:
            break
        start += step
    return out


def windows_for(arm: Tok, sents, sample: bool = False, ctx: int = CTX):
    idx = arm.index
    out = []
    for words in sents:
        ids, chars = arm.encode(words, sample=sample, index=idx)
        out.extend(windows(ids, chars, ctx))
    return out
