"""E29: train one arm for one seed on one stream and score the endpoints.

    python cree_morphology/experiments/e29/e29_run.py --arm bpe --seed 0 --stream full
    python cree_morphology/experiments/e29/e29_run.py --arm e29_r5 --seed 3 --stream recomb

One run = one (arm, seed, stream) JSON under ``results/e29_run/``.  An existing
file is replaced only with ``--force``.

Streams
-------
``full``      all 66,361 training sentences.  Used **only** by the 3-seed BPE
              reproduction check, which must land within ±0.02 bits/char of
              E28's 2.3925 and therefore has to see exactly E28's corpus.
``grid``      ``full`` minus the 2,000-sentence dev carve-out
              (``random.Random(29)``) - 64,361 sentences.  Every primary grid
              arm trains here; the dev slice is for tuning only.
``recomb``    every sentence containing a held-out `recomb` word removed
              (66,206 sentences).
``stemhold``  the same for the 77 held-out-stem words (66,101 sentences).
``low100k`` / ``low300k`` / ``low1m``  first N characters of ``grid``.

Objective (registered in prereg §8)
-----------------------------------
chunk arms: ``char_loss + end_loss + β·rate_loss + λ·code_loss`` with β = 1 and
the <end> term at weight 1.0 (it trains the decoder to stop; it is excluded from
bits/char).  BPE/Morfessor/char arms: plain next-unit cross-entropy.

Endpoints (prereg §5)
---------------------
C1  bits/char on ``data/lm_test.jsonl``;  C2  bits/char on the 77 `stemhold`
words;  B1  bits/char on the 80 `recomb` words;  B2  exact-match completion;
A1  same-ending cosine gap;  A2  ending-offset cosine.  Secondary: boundary
P/R/F1 on the key, chunks/word, chars per unit.

The human key is read **only** in scoring (ending groups, boundary gold, split
membership); no model input is derived from it.  No FST is loaded in this file.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_arch as A  # noqa: E402
import cree_morphology.experiments.e29.e29_budget as B  # noqa: E402
import cree_morphology.experiments.e29.e29_model as M  # noqa: E402
import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402
from cree_morphology.experiments.e28.e28_tok import load_payload, segment  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results"
OUT = RES / "e29_run"
DEV_SIZE, DEV_SEED = 2_000, 29
CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
BOS, EOS, PAD, SPACE = "<s>", "</s>", "<p>", "▁"
BATCH, LR, WD, CLIP = 16, 3e-4, 0.01, 1.0
STEPS_DEFAULT = 4_000
LAMBDAS = (0.01, 0.03, 0.1)          # Registered tuning grid, r = 5, seed 0.
BPE_UNIT_CTX = 128
CHAR_WINDOW = M.CHAR_WINDOW
TARGET = B.REFERENCE
TOL = B.TOLERANCE


# Data helpers
def read_words(path: Path) -> list[list[str]]:
    """E28's exact cleaning: strip punctuation, keep words of length > 1."""
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            words = [CLEAN.sub("", raw).lower()
                     for raw in json.loads(line)["text"].split()]
            words = [w for w in words if len(w) > 1]
            if words:
                out.append(words)
    return out


def dev_sentences() -> list[list[str]]:
    """The 2,000-sentence dev carve-out. This is the only slice tuning may inspect."""
    sents = read_words(DATA / "lm_train.jsonl")
    keep = sorted(random.Random(DEV_SEED).sample(range(len(sents)), DEV_SIZE))
    return [sents[i] for i in keep]


def held_out_words(stream: str) -> set[str]:
    pairs = S.pair_rows(S.load_key())
    if stream == "recomb":
        return {p["word"] for p in S.build_recomb(pairs)["test"]}
    if stream == "stemhold":
        return {p["word"] for p in S.build_stemhold(pairs)["test"]}
    return set()


def load_stream(stream: str) -> list[list[str]]:
    sents = read_words(DATA / "lm_train.jsonl")
    if stream == "full":
        return sents
    if stream in ("recomb", "stemhold"):
        held = held_out_words(stream)
        return [s for s in sents if not (set(s) & held)]
    if stream == "grid" or stream.startswith("low"):
        drop = set(random.Random(DEV_SEED).sample(range(len(sents)), DEV_SIZE))
        grid = [s for i, s in enumerate(sents) if i not in drop]
        if stream == "grid":
            return grid
        limit = {"low100k": 100_000, "low300k": 300_000,
                 "low1m": 1_000_000}[stream]
        out, total = [], 0
        for s in grid:
            total += sum(len(w) + 1 for w in s)
            if total > limit and out:
                break
            out.append(s)
        return out
    raise SystemExit(f"unknown stream {stream}")


# BPE / Morfessor arm: E28's unit stream
class PieceTok:
    """E28's vocabulary and segmentation, for the bpe and morfessor arms."""

    def __init__(self, arm: str):
        self.payload = load_payload(RES / "e28_tokenizers" / f"{arm}.json")
        pieces = list(self.payload["pieces"])
        assert len(pieces) == 1024 and len(set(pieces)) == 1024, len(pieces)
        self.vocab = [BOS, EOS, PAD, SPACE] + sorted(pieces)
        self.index = {p: i for i, p in enumerate(self.vocab)}
        assert len(self.index) == 1028

    def encode(self, words) -> tuple[list[int], list[int]]:
        ids, chars = [self.index[BOS]], [0]
        for w in words:
            ids.append(self.index[SPACE])
            chars.append(1)
            for p in segment(w, self.payload):
                ids.append(self.index.get(p, self.index[SPACE]))
                chars.append(len(p))
        ids.append(self.index[EOS])
        chars.append(0)
        return ids[:BPE_UNIT_CTX], chars[:BPE_UNIT_CTX]

    def encode_word(self, word) -> tuple[list[int], list[int]]:
        ids, chars = [self.index[SPACE]], [1]
        for p in segment(word, self.payload):
            ids.append(self.index.get(p, self.index[SPACE]))
            chars.append(len(p))
        return ids, chars

    def pieces(self, word) -> list[str]:
        return segment(word, self.payload)


# Character and chunk batching
def encode_row(words, width: int = CHAR_WINDOW):
    """Whole words only, so the window never cuts a word in half."""
    chars, wlen = [], []
    for w in words:
        ids = [M.SPACE_ID] + [M.ID.get(c, M.ID[M.UNK]) for c in w]
        if chars and len(chars) + len(ids) > width:
            break
        chars.extend(ids)
        wlen.extend([len(w)] * len(ids))
    chars, wlen = chars[:width], wlen[:width]
    return chars, wlen, len(chars)


def word_ids_of(chars: list[int], offset: int) -> list[int]:
    """Word ids from the ▁ marker, exactly as `e29_model.encode_sentence`."""
    out, wid = [], offset
    for i, c in enumerate(chars):
        if c == M.SPACE_ID and i:
            wid += 1
        out.append(wid)
    return out


def pack(rows, width: int | None = None):
    """rows: list of (chars, wlen, n) -> padded tensors, ids unique in batch."""
    width = width or max(r[2] for r in rows)
    b = len(rows)
    chars = torch.full((b, width), M.PAD_CHAR, dtype=torch.long)
    wids = torch.zeros((b, width), dtype=torch.long)
    wlen_at = torch.zeros((b, width), dtype=torch.long)
    offset = 0
    for i, (c, l, n) in enumerate(rows):
        n = min(n, width)
        chars[i, :n] = torch.tensor(c[:n])
        ids = word_ids_of(c[:n], offset)
        wids[i, :n] = torch.tensor(ids)
        wlen_at[i, :n] = torch.tensor(l[:n])
        offset += (max(ids) + 1) if n else 0
    rl = torch.tensor([min(r[2], width) for r in rows])
    return chars, wids, wlen_at, rl


# Models
def build(arm: str, seed: int):
    if arm in ("bpe", "morfessor"):
        return M.BpeLM(vocab=1028), PieceTok(arm)
    if arm in ("ngram_units", "ngram_words"):
        raise SystemExit("n-gram arms are scored by cree_morphology/experiments/e29/e29_ngram.py, not here")
    if arm == "char":
        return M.CharLM(192, CHAR_WINDOW), None
    if arm in ("lstm", "gru"):
        # Same unit stream (and therefore the same tokenizer) as `bpe`; only the
        # sequence mixer changes, so a difference is an architecture difference.
        return A.build_rnn(arm, seed), PieceTok("bpe")
    if arm.startswith("e29_"):
        return M.build_arm(arm, seed), None
    raise SystemExit(f"unknown arm {arm}")


def budget(model, arm: str) -> tuple[int, float]:
    total = sum(p.numel() for p in model.parameters())
    delta = (total - TARGET) / TARGET
    if arm in ("char", "ngram_units", "ngram_words"):
        return total, round(100 * delta, 3)   # no matched-budget claim
    if arm in ("lstm", "gru"):
        # Added architectures: ±1 % is the target, ±2 % is the assertion, so a
        # miss is reported at the recorded value instead of killing the run.
        assert abs(delta) <= 0.02, (arm, total, delta)
        return total, round(100 * delta, 3)
    assert abs(delta) <= TOL, (arm, total, delta)
    return total, round(100 * delta, 3)


def chunk_strings(out: dict, chars: torch.Tensor) -> list[str]:
    """Realised chunk strings in a batch, for the MDL type-frequency table."""
    strings: list[str] = []
    lens, starts = out["lens"], out["starts"]
    for b in range(chars.shape[0]):
        for k in range(lens.shape[1]):
            n = int(lens[b, k])
            if n <= 0:
                break
            s = int(starts[b, k])
            strings.append("".join(M.BYTES[int(chars[b, s + i])] for i in range(n)))
    return strings


# Training
def train(model, arm, tok, sents, steps, seed, device, lam, log=True):
    torch.manual_seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    if tok is not None:
        encoded = [(i, c) for i, c in (tok.encode(s) for s in sents)
                   if len(i) >= 3]
    else:
        encoded = [r for r in (encode_row(s) for s in sents) if r[2] >= 3]
    n = len(encoded)
    if n < BATCH:
        raise SystemExit(f"stream too small: {n} usable sentences")
    t0 = time.time()
    losses: list[float] = []
    for step in range(steps):
        idx = [(step * BATCH + j) % n for j in range(BATCH)]
        if tok is not None:
            rows = [encoded[k] for k in idx]
            width = min(BPE_UNIT_CTX, max(len(i) for i, _c in rows))
            x = torch.full((BATCH, width), tok.index[PAD], dtype=torch.long,
                           device=device)
            y = torch.full((BATCH, width), -100, dtype=torch.long, device=device)
            for k, (ids, _c) in enumerate(rows):
                m = min(len(ids), width)
                x[k, :m] = torch.tensor(ids[:m], device=device)
                y[k, :m - 1] = torch.tensor(ids[1:m], device=device)
            logits = model(x[:, :-1])["logits"]
            loss = F.cross_entropy(logits.reshape(-1, len(tok.index)),
                                   y[:, :width - 1].reshape(-1),
                                   ignore_index=-100)
        else:
            chars, wids, wlen, rl = pack([encoded[k] for k in idx])
            chars, wids, wlen, rl = (t.to(device) for t in (chars, wids, wlen, rl))
            out = model(chars, wids, wlen, rl)
            loss = out["char_loss"]
            if "end_loss" in out:
                loss = loss + out["end_loss"]
            if "rate_loss" in out:
                loss = loss + out["rate_loss"]
            if arm.startswith("e29_"):
                loss = loss + lam * out["code_loss"]
                if step % 20 == 0:
                    model.update_code(chunk_strings(out, chars))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        losses.append(float(loss))
        if log and (step + 1) % 500 == 0:
            print(f"    step {step + 1}/{steps} loss "
                  f"{statistics.mean(losses[-500:]):.4f} {time.time() - t0:.0f}s",
                  flush=True)
    return {"seconds": round(time.time() - t0, 1),
            "first_loss": round(statistics.mean(losses[:50]), 4),
            "last_loss": round(statistics.mean(losses[-50:]), 4),
            "sentences": n, "steps": steps}


# Evaluation
@torch.no_grad()
def bpc_text_bpe(model, tok, sents, device) -> float:
    """E28's accounting over lm_test: sum NLL / sum chars, byte for byte."""
    model.eval()
    prepared = [(i, c) for i, c in (tok.encode(s) for s in sents) if len(i) >= 3]
    nll = chars = 0.0
    for start in range(0, len(prepared), 32):
        chunk = prepared[start:start + 32]
        width = max(len(i) for i, _c in chunk)
        x = torch.full((len(chunk), width - 1), tok.index[PAD], dtype=torch.long,
                       device=device)
        for k, (ids, _c) in enumerate(chunk):
            x[k, :len(ids) - 1] = torch.tensor(ids[:-1], device=device)
        logp = F.log_softmax(model(x)["logits"], dim=-1)
        for k, (ids, clen) in enumerate(chunk):
            for t in range(len(ids) - 1):
                nll += -float(logp[k, t, ids[t + 1]])
                chars += clen[t + 1]
    return nll / chars


@torch.no_grad()
def bpc_text_chars(model, sents, device) -> float:
    """Characters only; the <end> token is excluded from bits/char."""
    model.eval()
    rows = [r for r in (encode_row(s) for s in sents) if r[2] >= 3]
    nll = tot = 0.0
    for start in range(0, len(rows), 16):
        chars, wids, wlen, rl = pack(rows[start:start + 16])
        chars, wids, wlen, rl = (t.to(device) for t in (chars, wids, wlen, rl))
        out = model(chars, wids, wlen, rl)
        if out["char_nll"].dim() == 3:                     # Chunk arm
            nll += float((out["char_nll"] * out["char_mask"]).sum())
            tot += float(out["char_mask"].sum())
        else:                                              # Char arm
            ar = torch.arange(chars.shape[1], device=device)[None, :]
            mask = (ar >= 1) & (ar <= rl[:, None] - 1)
            nll += float((out["char_nll"] * mask).sum())
            tot += float(mask.sum())
    return nll / tot


@torch.no_grad()
def bpc_word(model, tok, word, device) -> float | None:
    """One word in isolation, scored from its first unit: bits per character."""
    model.eval()
    if tok is not None:
        ids, clen = tok.encode_word(word)
        if len(ids) < 2:
            return None
        logp = F.log_softmax(
            model(torch.tensor([ids[:-1]], device=device))["logits"][0], dim=-1)
        nll = sum(-float(logp[t, ids[t + 1]]) for t in range(len(ids) - 1))
        chars = sum(clen[1:])
        return nll / chars if chars else None
    chars, wids, wlen, rl = pack([encode_row([word])])
    chars, wids, wlen, rl = (t.to(device) for t in (chars, wids, wlen, rl))
    out = model(chars, wids, wlen, rl)
    if out["char_nll"].dim() == 3:
        nll = float((out["char_nll"] * out["char_mask"]).sum())
        n = float(out["char_mask"].sum())
    else:
        ar = torch.arange(chars.shape[1], device=device)[None, :]
        mask = (ar >= 1) & (ar <= rl[:, None] - 1)
        nll = float((out["char_nll"] * mask).sum())
        n = float(mask.sum())
    return nll / n if n else None


@torch.no_grad()
def next_char_probs(model, tok, seq: list[str], device) -> torch.Tensor:
    """Distribution over the next character, marginalised from the arm's units.

    BPE/Morfessor predict pieces, so each piece's mass is credited to its first
    character and the model is re-run after every appended character - ordinary
    character-level greedy decoding with a subword model.  Chunk arms read the
    decoder slot that follows the last chunk's final character (the <end> slot),
    with <end> itself masked out by the caller.
    """
    if tok is not None:
        ids, _c = tok.encode_word("".join(seq))
        logp = F.log_softmax(
            model(torch.tensor([ids], device=device))["logits"][0, -1], dim=-1)
        probs = logp.exp()
        out = torch.zeros(M.V_CHAR, device=device)
        for p, i in tok.index.items():
            if p in (BOS, EOS, PAD, SPACE) or not p:
                continue
            ch = p.lstrip("▁")[0]
            out[M.ID.get(ch, M.ID[M.UNK])] += probs[i]
        return out
    chars, wids, wlen, rl = pack([encode_row(["".join(seq)])])
    chars, wids, wlen, rl = (t.to(device) for t in (chars, wids, wlen, rl))
    out = model(chars, wids, wlen, rl)
    if out["logits"].dim() == 4:                  # (B, C, S, V_DEC)
        slot = min(int(out["lens"][0, -1]), M.DEC_MAX)
        vec = out["logits"][0, -1, slot, :M.V_CHAR]
    else:                                         # (B, T, V_CHAR)
        vec = out["logits"][0, int(rl[0]) - 1, :M.V_CHAR]
    return F.softmax(vec, dim=-1)


@torch.no_grad()
def complete(model, tok, word: str, device, max_steps: int = 24) -> str:
    """First half given, rest greedily decoded; exact match is B2."""
    got = list(word[:max(1, len(word) // 2)])
    blocked = [M.ID[b] for b in (M.BOS, M.EOS, M.PAD, M.SPACE, M.UNK)]
    for _ in range(max_steps):
        if len(got) >= len(word):
            break
        probs = next_char_probs(model, tok, got, device).clone()
        probs[blocked] = 0.0
        got.append(M.BYTES[int(probs.argmax())])
    return "".join(got)


@torch.no_grad()
def word_reprs(model, arm, tok, strings, device) -> dict[str, torch.Tensor]:
    """Unit states averaged over a string's chunks (BPE: mean piece embedding)."""
    model.eval()
    reps = {}
    for w in strings:
        if tok is not None:
            ids, _c = tok.encode_word(w)
            reps[w] = model.tok(torch.tensor([ids[1:]], device=device)).mean(dim=1)[0]
            continue
        chars, wids, wlen, rl = pack([encode_row([w])])
        chars, wids, wlen, rl = (t.to(device) for t in (chars, wids, wlen, rl))
        out = model(chars, wids, wlen, rl)
        if arm == "char":
            h = model.tok(chars)[0, :int(rl[0])]
            reps[w] = h.mean(dim=0)
            continue
        h, s = model.encoder(chars)
        v = M.pool_chunks(h, torch.sigmoid(s), out["chunk_id"], out["lens"], False)[0]
        reps[w] = v.mean(dim=0)
    return reps


def _cos(a, b) -> float:
    return float(F.cosine_similarity(a[None], b[None]))


def a1_a2(reps: dict[str, torch.Tensor], pairs: list[dict]) -> dict:
    """A1 same-ending gap and A2 offset cosine, computed on the key's own readings."""
    ending, stem = {}, {}
    for p in pairs:
        ending.setdefault(p["word"], p["ending"])
        stem.setdefault(p["word"], p["stem"])
    words = sorted(w for w in ending if w in reps)
    same, diff = [], []
    for i, a in enumerate(words):
        for b in words[i + 1:]:
            c = _cos(reps[a], reps[b])
            (same if ending[a] == ending[b] else diff).append(c)
    offs, by_end = {}, collections.defaultdict(list)
    for w in words:
        if stem[w] in reps:
            offs[w] = reps[w] - reps[stem[w]]
            by_end[ending[w]].append(w)
    off_cos = [_cos(offs[a], offs[b])
               for grp in by_end.values() for i, a in enumerate(grp) for b in grp[i + 1:]]
    return {
        "A1_same_ending_cosine": round(statistics.mean(same), 4) if same else None,
        "A1_other_cosine": round(statistics.mean(diff), 4) if diff else None,
        "A1_gap": round(statistics.mean(same) - statistics.mean(diff), 4)
        if same and diff else None,
        "A2_offset_cosine": round(statistics.mean(off_cos), 4) if off_cos else None,
        "A1_pairs": len(same) + len(diff), "A2_pairs": len(off_cos),
    }


def boundary_f1(seg: dict[str, list[str]], gold: dict[str, str], words) -> dict:
    tp = fp = fn = exact = 0
    for w in words:
        g, p = gold.get(w), seg.get(w)
        if g is None:
            continue
        gs, pos = set(), 0
        for part in [x for x in g.split("|") if x][:-1]:
            pos += len(part)
            gs.add(pos)
        if not p:
            fn += len(gs)
            continue
        ps, pos = set(), 0
        for part in p[:-1]:
            pos += len(part)
            ps.add(pos)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
        exact += int(gs == ps)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "exact": round(exact / len(words), 4) if words else None,
            "words": len(words)}


# Added system, reported as a deviation: four tasks of increasing context,
# scored as bits per target character. All arms see the same sampled items,
# and these numbers never enter the registered Holm family.
LADDER_SEED, LADDER_WORDS, LADDER_WORD_ITEMS = 29, 400, 300
LADDER_SENT, LADDER_PARA = 200, 200
LADDER_CTX_CHARS, LADDER_TGT_CHARS, LADDER_TOTAL_CAP = 320, 240, 560


def read_records(path: Path) -> list[dict]:
    """Sentences with their doc id, so "paragraph" means one document run."""
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            words = [CLEAN.sub("", raw).lower() for raw in rec["text"].split()]
            words = [w for w in words if len(w) > 1]
            if words:
                out.append({"doc": rec.get("doc_id"), "words": words})
    return out


def _chars(words) -> int:
    return sum(len(w) + 1 for w in words)


def _trim(ctx, tgt, ctx_cap=LADDER_CTX_CHARS, tgt_cap=LADDER_TGT_CHARS):
    """Keep the start of the target and the end of the context, inside the window."""
    tgt = list(tgt)
    while tgt and _chars(tgt) > tgt_cap:
        tgt.pop()
    ctx = list(ctx)
    while ctx and _chars(ctx) + _chars(tgt) > LADDER_TOTAL_CAP:
        ctx.pop(0)
    return ctx, tgt


def ladder_items() -> dict:
    """Deterministic ladder sample from `lm_test.jsonl` only."""
    recs = read_records(DATA / "lm_test.jsonl")
    rng = random.Random(LADDER_SEED)
    vocab = sorted({w for r in recs for w in r["words"]})
    words = sorted(rng.sample(vocab, min(LADDER_WORDS, len(vocab))))

    positions = [(i, r["words"]) for r in recs for i in range(1, len(r["words"]))]
    pick = sorted(random.Random(LADDER_SEED).sample(
        range(len(positions)), min(LADDER_WORD_ITEMS, len(positions))))
    next_word = []
    for k in pick:
        i, ws = positions[k]
        ctx, tgt = _trim(ws[max(0, i - 4):i], [ws[i]])
        if ctx and tgt:
            next_word.append((ctx, tgt))

    sent, para = [], []
    for i in range(len(recs) - 1):
        nxt = recs[i + 1]
        if recs[i]["doc"] != nxt["doc"]:
            continue
        ctx, tgt = _trim(recs[i]["words"], nxt["words"])
        if ctx and tgt:
            sent.append((ctx, tgt))
        block = [recs[j]["words"] for j in range(max(0, i - 3), i + 1)
                 if recs[j]["doc"] == nxt["doc"]]
        ctx, tgt = _trim([w for s in block for w in s], nxt["words"])
        if ctx and tgt:
            para.append((ctx, tgt))
    sent = random.Random(LADDER_SEED).sample(sent, min(LADDER_SENT, len(sent)))
    para = random.Random(LADDER_SEED + 1).sample(para, min(LADDER_PARA, len(para)))
    return {"words": words, "next_word": next_word, "sentence": sent,
            "paragraph": para}


@torch.no_grad()
def row_nll(model, arm: str, tok, words, device) -> tuple[float, int]:
    """Total NLL of one word sequence and the characters it covers."""
    if not words:
        return 0.0, 0
    if tok is not None:
        ids, clen = tok.encode(words)
        ids, clen = ids[:-1], clen[:-1]      # Drop EOS: it carries no characters.
        if len(ids) < 2:
            return 0.0, 0
        logits = model(torch.tensor([ids], device=device))["logits"][0]
        logp = F.log_softmax(logits, dim=-1)
        nll = sum(-float(logp[t, ids[t + 1]]) for t in range(len(ids) - 1))
        return nll, int(sum(clen[1:]))
    chars, wids, wlen, rl = pack([encode_row(words)])
    chars, wids, wlen, rl = (t.to(device) for t in (chars, wids, wlen, rl))
    out = model(chars, wids, wlen, rl)
    if out["char_nll"].dim() == 3:
        return (float((out["char_nll"] * out["char_mask"]).sum()),
                int(out["char_mask"].sum()))
    ar = torch.arange(chars.shape[1], device=device)[None, :]
    mask = (ar >= 1) & (ar <= rl[:, None] - 1)
    return float((out["char_nll"] * mask).sum()), int(mask.sum())


@torch.no_grad()
def cond_nll(model, arm, tok, ctx, tgt, device) -> tuple[float, int]:
    """NLL of `tgt` given `ctx`, by subtracting the prefix's own NLL.

    Valid because every arm is causal and (for chunk arms) the cuts are causal:
    appending text cannot change the likelihood of what came before it.  The
    identity is asserted in `tests/test_e29_extra.py`.
    """
    full, ch_full = row_nll(model, arm, tok, list(ctx) + list(tgt), device)
    pre, ch_pre = row_nll(model, arm, tok, list(ctx), device)
    return full - pre, ch_full - ch_pre


def _blocked() -> list[int]:
    return [M.ID[b] for b in (M.BOS, M.EOS, M.PAD, M.SPACE, M.UNK)]


def morpheme_prefixes(model, arm, tok, words, device) -> list[str]:
    """Each word's first chunk under its own segmenter; chars for the char arm."""
    if tok is not None:
        return [tok.pieces(w)[0] for w in words]
    if arm == "char":
        return [w[:2] for w in words]
    segs = M.segment_words(copy.deepcopy(model).to("cpu"), words, tau=0.5)
    out = []
    for w, pieces in zip(words, segs):
        first = [p.lstrip("▁") for p in pieces if p.lstrip("▁")]
        out.append(first[0] if first else w[:2])
    return out


@torch.no_grad()
def morpheme_completion(model, tok, words, prefixes, device) -> dict:
    """Complete each word from its first chunk: teacher-forced BPC + greedy match."""
    blocked = _blocked()
    nll = chars = exact = 0
    for w, pre in zip(words, prefixes):
        k = max(1, min(len(pre), len(w) - 1))
        if len(w) < 2:
            continue
        for j in range(k, len(w)):
            probs = next_char_probs(model, tok, list(w[:j]), device)
            idx = M.ID.get(w[j], M.ID[M.UNK])
            nll += -math.log(max(float(probs[idx]), 1e-12))
            chars += 1
        got = list(w[:k])
        for _ in range(len(w) - k):
            probs = next_char_probs(model, tok, got, device).clone()
            probs[blocked] = 0.0
            got.append(M.BYTES[int(probs.argmax())])
        exact += int("".join(got) == w)
    return {"bpc": round(nll / chars, 4) if chars else None,
            "exact": round(exact / len(words), 4) if words else None,
            "words": len(words)}


def run_ladder(model, arm: str, tok, device) -> dict:
    items = ladder_items()
    model.eval()
    out = {}
    comp = morpheme_completion(model, tok, items["words"],
                               morpheme_prefixes(model, arm, tok, items["words"],
                                                 device), device)
    out["L_morph_bpc"], out["L_morph_exact"] = comp["bpc"], comp["exact"]
    out["L_morph_words"] = comp["words"]
    for name, key in (("word", "next_word"), ("sent", "sentence"),
                      ("para", "paragraph")):
        nll = chars = 0
        for ctx, tgt in items[key]:
            n, c = cond_nll(model, arm, tok, ctx, tgt, device)
            nll += n
            chars += c
        out[f"L_{name}_bpc"] = round(nll / chars, 4) if chars else None
        out[f"L_{name}_items"] = len(items[key])
    return out


# CLI
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stream", default="grid")
    ap.add_argument("--steps", type=int, default=STEPS_DEFAULT)
    ap.add_argument("--lam", type=float, default=0.03, help="MDL weight, chunk arms")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="20 steps, no endpoint scoring")
    ap.add_argument("--ladder", action="store_true",
                    help="also score the four-task context ladder")
    ap.add_argument("--seg-out", default=None,
                    help="write this run's segmentations of the key words")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    lam_tag = f"_lam{args.lam:g}" if args.arm.startswith("e29_") else ""
    tag = f"{args.arm}_s{args.seed}_{args.stream}{lam_tag}"
    path = outdir / f"{tag}.json"
    if path.exists() and not args.force:
        print(f"{path.name} exists; use --force")
        return 0

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    steps = 20 if args.smoke else args.steps
    sents = load_stream(args.stream)
    print(f"{tag}: {len(sents)} sentences, {steps} steps, {device}", flush=True)

    # Seed before construction, as E28 did, so the bpe arm reproduces E28's
    # per-seed values and not merely its mean.
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, tok = build(args.arm, args.seed)
    params, delta = budget(model, args.arm)
    print(f"  params {params:,} ({delta:+.2f}% vs {TARGET:,})", flush=True)

    info = train(model, args.arm, tok, sents, steps, args.seed, device, args.lam)
    result = {"arm": args.arm, "seed": args.seed, "stream": args.stream,
              "steps": steps, "sentences": len(sents),
              "lam": args.lam if args.arm.startswith("e29_") else None,
              "params": params, "delta_params_pct": delta, "train": info,
              "device": str(device), "torch": torch.__version__}
    if args.smoke:
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print("smoke ok ->", path.name)
        return 0

    t0 = time.time()
    # The MDL code term is a *training* objective; scoring does not need it and
    # recomputing it on every evaluation forward dominates the cost (thousands
    # of completion steps).  Turning it off cannot change a likelihood.
    if args.arm.startswith("e29_"):
        model.mdl = False
    test = read_words(DATA / "lm_test.jsonl")
    result["C1_bpc"] = round(bpc_text_bpe(model, tok, test, device) if tok is not None
                             else bpc_text_chars(model, test, device), 4)
    print(f"  C1 {result['C1_bpc']} ({time.time() - t0:.0f}s)", flush=True)
    if args.stream == "grid" or args.stream.startswith("low"):
        dev = dev_sentences()
        result["dev_bpc"] = round(
            bpc_text_bpe(model, tok, dev, device) if tok is not None
            else bpc_text_chars(model, dev, device), 4)
        print(f"  dev {result['dev_bpc']} (tuning slice)", flush=True)

    pairs = S.pair_rows(S.load_key())
    rec_words = sorted({p["word"] for p in S.build_recomb(pairs)["test"]})
    hold_words = sorted({p["word"] for p in S.build_stemhold(pairs)["test"]})

    def item_bpc(words):
        """Per-word bits/char.  Stored per item: the registered bootstrap for
        B1/B2/C2 resamples these items, so a mean alone would be unusable."""
        out = {w: bpc_word(model, tok, w, device) for w in words}
        vals = [v for v in out.values() if v is not None]
        return (round(statistics.mean(vals), 4) if vals else None), out

    result["B1_bpc"], b1_items = item_bpc(rec_words)
    result["C2_bpc"], c2_items = item_bpc(hold_words)
    result["B1_per_item"] = b1_items
    result["C2_per_item"] = c2_items
    print(f"  B1 {result['B1_bpc']} C2 {result['C2_bpc']} "
          f"({time.time() - t0:.0f}s)", flush=True)
    hits = [int(complete(model, tok, w, device) == w) for w in rec_words]
    result["B2_exact_match"] = round(sum(hits) / len(hits), 4)
    result["B2_items"] = len(hits)
    result["B2_hits"] = dict(zip(rec_words, hits))
    print(f"  B2 {result['B2_exact_match']} ({time.time() - t0:.0f}s)", flush=True)

    strings = sorted({p["word"] for p in pairs} | {p["stem"] for p in pairs})
    result.update(a1_a2(word_reprs(model, args.arm, tok, strings, device), pairs))
    print(f"  A1 {result['A1_gap']} A2 {result['A2_offset_cosine']} "
          f"({time.time() - t0:.0f}s)", flush=True)

    gold = {}
    for r in S.load_key():
        gold.setdefault(r["word"], r["split"])
    if tok is not None:
        seg = {w: tok.pieces(w) for w in gold}
    elif args.arm != "char":
        # `segment_words` builds its own CPU tensors, so segment with a CPU copy
        # rather than moving that helper's inputs (it is covered by its own
        # tests and is not changed here).
        segs = M.segment_words(copy.deepcopy(model).to("cpu"), list(gold), tau=0.5)
        seg = {w: [p.lstrip("▁") for p in ps if p.lstrip("▁")]
               for w, ps in zip(gold, segs)}
    else:
        seg = {}
    result["boundary_f1_key"] = boundary_f1(seg, gold, sorted(gold)) if seg else None
    if args.seg_out:
        Path(args.seg_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.seg_out).write_text(json.dumps(
            {"arm": args.arm, "seed": args.seed, "segments": seg},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    result["per_word_items"] = {"B1": len(rec_words), "C2": len(hold_words)}
    if args.ladder:
        result.update(run_ladder(model, args.arm, tok, device))
        print(f"  ladder morph {result['L_morph_bpc']} word "
              f"{result['L_word_bpc']} sent {result['L_sent_bpc']} para "
              f"{result['L_para_bpc']} ({time.time() - t0:.0f}s)", flush=True)
    result["eval_seconds"] = round(time.time() - t0, 1)

    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "train"}, indent=1))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
