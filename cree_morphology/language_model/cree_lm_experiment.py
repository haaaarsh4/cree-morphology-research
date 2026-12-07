"""Standalone Cree tokenization experiment: train two small LMs, differ only in tokenizer.

This does not import anything from any other project in the repository. It needs
only the three data files in ../data.

    python cree_morphology/language_model/cree_lm_experiment.py --build
    python cree_morphology/language_model/cree_lm_experiment.py --arm standard --steps 400
    python cree_morphology/language_model/cree_lm_experiment.py --arm barrier  --steps 400
    python cree_morphology/language_model/cree_lm_experiment.py --arm standard --eval
    python cree_morphology/language_model/cree_lm_experiment.py --arm barrier  --eval

Design
------
* Tokenizers: BPE learned on Cree training word types. The `barrier` arm forbids
  merges across a heuristic morpheme boundary during learning only; at inference
  both arms encode unmarked words by greedy longest-match against their own piece
  vocabulary.
* Model: 4-layer pre-norm transformer, d=192, 4 heads, context 128, tied
  embeddings. Identical for both arms, identical seeds and identical *sentence*
  order, so the only difference is segmentation.
* Metric: bits per character (BPC) on held-out text, reported separately for
  tokens inside word forms never seen in training and for all tokens. BPC is
  comparable across tokenizers; perplexity is not.
* Word completion: greedy generation of a held-out final word from its sentence
  context; exact match, separately for seen and unseen target words.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import time
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

BOS, EOS, PAD, SPACE = "<s>", "</s>", "<p>", "▁"
BARRIER = "|"
CTX = 128
D_MODEL = 192
N_HEAD = 4
N_LAYER = 4
BATCH = 16
LR = 3e-4
SEED = 17

CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")

PREFIXES = [
    "ekayan", "ekan", "ekwa", "kayk", "kayi", "meka", "nama", "namoya",
    "kaki", "kik", "kita", "kici", "kisi", "osam", "wika", "wina", "ano", "api",
    "e", "ka", "ki", "ke", "ma", "me", "ni", "pe", "ta", "wa", "wi", "na", "pa",
]
SUFFIXES = [
    "kopan", "kwan", "ikow", "iski", "iwak", "iwew", "ahk", "ehk", "ihk",
    "ohk", "ak", "ik", "uk", "an", "in", "on", "aw", "ew", "iw", "ow", "win",
    "wak", "wa", "ni", "na", "ki", "ka", "si", "sk", "k", "w", "a", "e", "i",
]


def segment(word: str) -> list[str]:
    """Greedy surface segmentation; a documented stand-in for the FST."""
    w = word
    if len(w) <= 3:
        return [w]
    parts: list[str] = []
    changed = True
    while changed and len(w) > 4:
        changed = False
        for p in PREFIXES:
            if w.startswith(p) and len(w) - len(p) >= 3:
                parts.append(p)
                w = w[len(p):]
                changed = True
                break
    suffixes: list[str] = []
    changed = True
    while changed and len(w) > 4:
        changed = False
        for s in SUFFIXES:
            if w.endswith(s) and len(w) - len(s) >= 2:
                suffixes.insert(0, s)
                w = w[:-len(s)]
                changed = True
                break
    return parts + [w] + suffixes


def read_rows(name: str) -> list[dict]:
    with (DATA / name).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def words_of(text: str) -> list[str]:
    return [w for w in (CLEAN.sub("", x).lower() for x in text.split()) if len(w) > 1]


def splits():
    train = [words_of(r["text"]) for r in read_rows("lm_train.jsonl")]
    test = [words_of(r["text"]) for r in read_rows("lm_test.jsonl")]
    return [s for s in train if s], [s for s in test if s]


def learn_bpe(word_counts: collections.Counter, n_merges: int,
              barrier: bool, segmenter=None) -> list[tuple[str, str]]:
    """Standard or boundary-blocked BPE.

    `segmenter` defaults to the heuristic inventory above. Later arms pass the FST
    gold, which keeps the merge procedure identical while changing only the gold
    standard; that is the fstbarrier counterfactual.
    """
    segmenter = segmenter or segment
    seqs: dict[str, list[str]] = {}
    for word in word_counts:
        if barrier:
            units, first = [], True
            for part in segmenter(word):
                if not first:
                    units.append(BARRIER)
                units.extend(part)
                first = False
            seqs[word] = units
        else:
            seqs[word] = list(word)

    pair_counts: collections.Counter = collections.Counter()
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
        pair, _ = pair_counts.most_common(1)[0]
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
            merged, i = [], 0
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
    return merges


ALPHABET = {chr(c) for c in range(97, 123)} | set("âêîôûāēīōū'-")


def rank_cut_active(merges: list[tuple[str, str]], cut: int) -> set[str]:
    """Pieces reachable when merges ranked >= `cut` are never applied.

    The vocabulary is unchanged (all pieces stay in the embedding), but the
    encoder can only emit these. That is exactly the AB6 manipulation: hold the
    model and its piece inventory fixed, move only segmentation granularity.
    """
    return ALPHABET | {a + b for a, b in merges[:cut]}


def active_from(payload: dict) -> set[str] | None:
    """The encoder's producible set, if the vocabulary file restricts it.

    Two forms: an explicit `active` list (a vocabulary padded with pieces that
    exist only to occupy parameter slots), or `rank_cut` (a BPE vocabulary whose
    high-rank merges are disabled). Absent both, every piece is producible.
    """
    if payload.get("active"):
        return set(payload["active"])
    cut = payload.get("rank_cut")
    if cut is not None:
        return rank_cut_active([tuple(p) for p in payload["merges"]], int(cut))
    return None


class Encoder:
    """Greedy longest-match over the learned piece vocabulary.

    Every merge output is a piece, so any string is encodable from the alphabet
    and the merge list; there are no unknown tokens. If `segmenter` is set, the
    word is first cut at that segmenter's morphs (the `fstseg` oracle) and each
    morph is then encoded greedily from the same vocabulary.

    `active` restricts what the encoder may *emit* while leaving `pieces` (and
    therefore the model's vocabulary and parameter count) untouched. This is the
    mechanism for the AB6 granularity control: same inventory, coarser pieces
    unavailable.
    """

    def __init__(self, merges: list[tuple[str, str]], _counts=None,
                 active: set[str] | None = None, dropout: float = 0.0,
                 dropout_seed: int = 0):
        pieces = set(ALPHABET)
        for a, b in merges:
            pieces.add(a + b)
        self.pieces = sorted(pieces, key=len, reverse=True)
        self._set = set(pieces)
        self._active = (set(active) | ALPHABET) if active is not None else self._set
        self.maxlen = max(len(p) for p in self._active)
        self.segmenter = None
        self.dropout = float(dropout or 0.0)
        self.dropout_seed = int(dropout_seed)
        self._rank = {tuple(p): i for i, p in enumerate(merges)} if self.dropout else None

    def __call__(self, word: str) -> list[str]:
        if self.segmenter is not None:
            morphs = self.segmenter(word)
            if morphs:
                out: list[str] = []
                for morph in morphs:
                    out.extend(self._greedy(morph))
                return out
        if self._rank:
            return self._merge_dropout(word)
        return self._greedy(word)

    def _merge_dropout(self, word: str) -> list[str]:
        """BPE with a merge skipped stochastically (Provilkov et al. 2020).

        Deterministic per *word type* (`zlib.crc32`, not `hash`) so training and
        evaluation see one fixed segmentation per word, while high-rank merges are
        still applied somewhere in the corpus. That is what keeps every one of the
        1,066 pieces producible while raising average fertility: a rank *cut* would
        simply delete the rare pieces, which is a different manipulation.
        """
        rng = random.Random((zlib.crc32(word.encode("utf-8"))
                             ^ self.dropout_seed) & 0xFFFFFFFF)
        seq = list(word)
        blocked: set[tuple[str, str]] = set()
        while True:
            best = None
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                if pair in blocked:
                    continue
                r = self._rank.get(pair)
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                return seq
            _, i = best
            pair = (seq[i], seq[i + 1])
            if rng.random() < self.dropout:
                blocked.add(pair)
                continue
            seq[i:i + 2] = [seq[i] + seq[i + 1]]

    def _greedy(self, word: str) -> list[str]:
        out, i = [], 0
        while i < len(word):
            for size in range(min(self.maxlen, len(word) - i), 0, -1):
                cand = word[i:i + size]
                if cand in self._active:
                    out.append(cand)
                    i += size
                    break
            else:
                out.append(word[i])
                i += 1
        return out

    def finalise(self) -> None:
        self._set = set(self.pieces)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.attn = nn.MultiheadAttention(D_MODEL, N_HEAD, batch_first=True)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, 4 * D_MODEL), nn.GELU(),
                                 nn.Linear(4 * D_MODEL, D_MODEL))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, D_MODEL)
        self.pos = nn.Embedding(CTX, D_MODEL)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.register_buffer("mask", torch.triu(
            torch.full((CTX, CTX), float("-inf")), diagonal=1), persistent=False)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))[None]
        for b in self.blocks:
            h = b(h, self.mask[:x.shape[1], :x.shape[1]])
        return self.head(self.ln(h))


def build_vocab(merges: list[tuple[str, str]], train_sents) -> dict[str, int]:
    specials = [BOS, EOS, PAD, SPACE]
    # Full piece set on purpose: a restricted-encoder arm still pays for and owns
    # every piece, which is what makes its parameter count comparable.
    enc = Encoder(merges)
    pieces = set(enc.pieces)
    for s in train_sents[:2000]:
        for w in s:
            pieces.update(enc(w))
    vocab = specials + sorted(pieces)
    return {t: i for i, t in enumerate(vocab)}


def encode_sent(sent: list[str], enc: Encoder, index: dict[str, int],
                train_types: set[str], final_eos: bool = True):
    ids, chars, unseen = [], [], []
    ids.append(index[BOS]); chars.append(0); unseen.append(False)
    for w in sent:
        ids.append(index[SPACE]); chars.append(1); unseen.append(False)
        u = w not in train_types
        for p in enc(w):
            ids.append(index[p])
            chars.append(len(p))
            unseen.append(u)
    if final_eos:
        ids.append(index[EOS]); chars.append(0); unseen.append(False)
    return ids, chars, unseen


def build_tokenizers(n_merges: int, train_sents):
    counts = collections.Counter(w for s in train_sents for w in s)
    learning = collections.Counter(dict(counts.most_common(30_000)))
    out = {}
    for arm in ("standard", "barrier"):
        t0 = time.time()
        merges = learn_bpe(learning, n_merges, barrier=(arm == "barrier"))
        out[arm] = {"merges": merges, "seconds": round(time.time() - t0, 1),
                    "requested": n_merges, "realised": len(merges)}
        print(f"{arm}: {len(merges)} merges in {time.time()-t0:.1f}s", flush=True)
    return out


_FST_SEGMENTER = None


def encoder_from(merges, train_sents=None, active=None, dropout=0.0, dropout_seed=0):
    enc = Encoder([tuple(p) for p in merges], active=active, dropout=dropout,
                  dropout_seed=dropout_seed)
    if _FST_SEGMENTER is not None:
        enc.segmenter = _FST_SEGMENTER
    return enc


def get_model(vocab_size: int, ckpt: Path):
    model = TinyLM(vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    step = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
    return model, opt, step


def train(arm: str, add_steps: int, n_merges: int, seed: int = SEED):
    torch.manual_seed(seed)
    train_sents, test_sents = splits()
    payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
    enc = encoder_from(payload["merges"], train_sents,
                       dropout=payload.get("dropout", 0.0))
    train_types = {w for s in train_sents for w in s}
    index = build_vocab(payload["merges"], train_sents)
    ckpt = RESULTS / f"model_{arm}_s{seed}.pt"

    encoded = [encode_sent(s, enc, index, train_types)[0] for s in train_sents]
    encoded = [e[:CTX] for e in encoded]
    model, opt, step = get_model(len(index), ckpt)
    model.train()
    t0 = time.time()
    for i in range(add_steps):
        batch = []
        for j in range(BATCH):
            k = (step * BATCH + j) % len(encoded)
            row = encoded[k]
            if len(row) < 3:
                row = [index[BOS], index[EOS]]
            batch.append(row)
        width = min(CTX, max(len(r) for r in batch))
        x = torch.full((BATCH, width), index[PAD], dtype=torch.long)
        y = torch.full((BATCH, width), -100, dtype=torch.long)
        for k, row in enumerate(batch):
            n = min(len(row), width)
            x[k, :n] = torch.tensor(row[:n])
            y[k, :n - 1] = torch.tensor(row[1:n])
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, len(index)), y[:, :width - 1].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if (i + 1) % 100 == 0:
            print(f"{arm} step {step} loss {loss.item():.3f} "
                  f"{time.time()-t0:.1f}s", flush=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "step": step, "arm": arm}, ckpt)
    print(f"{arm}: saved step {step} to {ckpt.name}", flush=True)


@torch.no_grad()
def evaluate(arm: str, seed: int = SEED, active=None, dropout: float = 0.0):
    train_sents, test_sents = splits()
    payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
    enc = encoder_from(payload["merges"], train_sents, active=active, dropout=dropout)
    train_types = {w for s in train_sents for w in s}
    index = build_vocab(payload["merges"], train_sents)
    model, _, step = get_model(len(index), RESULTS / f"model_{arm}_s{seed}.pt")
    model.eval()

    nll = 0.0
    nll_unseen = 0.0
    chars = 0
    chars_unseen = 0
    correct = correct_unseen = total = total_unseen = 0
    word_total = word_exact = 0
    word_unseen_total = word_unseen_exact = 0

    for sent in test_sents:
        ids, clen, unl = encode_sent(sent, enc, index, train_types)
        ids = ids[:CTX]
        clen, unl = clen[:CTX], unl[:CTX]
        if len(ids) < 3:
            continue
        x = torch.tensor([ids[:-1]])
        logits = model(x)[0]
        logp = F.log_softmax(logits, dim=-1)
        for t in range(len(ids) - 1):
            gold = ids[t + 1]
            lp = logp[t, gold].item()
            nll += -lp
            chars += clen[t + 1]
            pred = int(logits[t].argmax())
            total += 1
            correct += int(pred == gold)
            if unl[t + 1]:
                nll_unseen += -lp
                chars_unseen += clen[t + 1]
                total_unseen += 1
                correct_unseen += int(pred == gold)

        # word completion: prompt = everything before the final word, no EOS
        last = sent[-1]
        prompt_ids = encode_sent(sent[:-1], enc, index, train_types,
                                 final_eos=False)[0]
        if len(prompt_ids) >= CTX - 8:
            continue
        ids2 = list(prompt_ids)
        out = []
        for _ in range(min(20, CTX - len(ids2))):
            logits2 = model(torch.tensor([ids2]))[0, -1]
            nxt = int(logits2.argmax())
            if nxt in (index[EOS], index[PAD]):
                break
            if nxt == index[SPACE] and out:
                break
            if nxt == index[SPACE]:
                ids2.append(nxt)
                continue
            out.append(_piece_of(nxt))
            ids2.append(nxt)
        guess = "".join(out)
        word_total += 1
        ok = guess == last
        word_exact += int(ok)
        if last not in train_types:
            word_unseen_total += 1
            word_unseen_exact += int(ok)

    res = {
        "arm": arm,
        "final_step": step,
        "vocab": len(index),
        "merges": len(payload["merges"]),
        "bits_per_char_all": round(nll / max(1, chars) / math.log(2), 4),
        "bits_per_char_unseen": round(nll_unseen / max(1, chars_unseen) / math.log(2), 4),
        "next_token_acc_all": round(correct / max(1, total), 4),
        "next_token_acc_unseen": round(correct_unseen / max(1, total_unseen), 4),
        "word_completion_exact": round(word_exact / max(1, word_total), 4),
        "word_completion_exact_unseen": round(word_unseen_exact / max(1, word_unseen_total), 4),
        "chars": chars, "chars_unseen": chars_unseen,
        "unseen_tokens": total_unseen,
        "completion_items": word_total,
        "completion_items_unseen": word_unseen_total,
    }
    return res


def _piece_of(idx: int) -> str:
    return _REV.get(idx, "")


_REV: dict[int, str] = {}


def main() -> int:
    global _REV

    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--merges", type=int, default=600)
    ap.add_argument("--arm", choices=["standard", "barrier", "fstbarrier",
                                      "morphvocab", "fstseg"])
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(min(32, torch.get_num_threads()))

    global _FST_SEGMENTER
    if args.arm == "fstseg":
        # Upper bound only: uses the FST at inference, so it is not deployable.
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from cree_morphology.common.fst_index import FSTIndex
        _fst = FSTIndex()

        def _seg(word: str):
            gold = _fst.analyse(word)
            return [m for m in gold["segmented"].split("|") if m] if gold else None

        _FST_SEGMENTER = _seg

    if args.build:
        train_sents, _ = splits()
        out = build_tokenizers(args.merges, train_sents)
        for arm, payload in out.items():
            (RESULTS / f"merges_{arm}.json").write_text(json.dumps(payload))
        print(json.dumps({k: v["realised"] for k, v in out.items()}))
        return 0

    if args.arm and args.steps:
        train(args.arm, args.steps, args.merges, args.seed)

    if args.arm and args.eval:
        train_sents, _ = splits()
        payload = json.loads((RESULTS / f"merges_{args.arm}.json").read_text())
        index = build_vocab(payload["merges"], train_sents)
        _REV = {i: t for t, i in index.items()}
        res = evaluate(args.arm, args.seed)
        res["seed"] = args.seed
        path = RESULTS / f"eval_{args.arm}_s{args.seed}.json"
        path.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
