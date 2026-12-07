"""E32: arms, side information and the model.  One vocabulary, 1,024 pieces.

The design is `docs/PREREGISTRATION_E32.md`.  This module only supplies the
pieces it names:

* the twelve trained arms (§C) and what each switches on;
* BPE tokenisation with **morpheme side information** taken from the frozen
  unsupervised SAMDS payload, never from the human key;
* compositional character-trigram features inside a BPE token;
* the Morfessor lattice sampler and its exact segmentation log-probabilities,
  used for training with sampled segmentations and for the importance-sampled
  marginal;
* `windows()` and a scorer that returns per-target log-probabilities, so
  per-word NLL (the thing E31 did not store) exists for every E32 run.

Everything that touches text goes through `e31_lib`, so the split, the decoder
and the no-truncation rule are literally E31's and cannot drift.
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2E = 1.4426950408889634
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_model as M  # noqa: E402
import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402
import cree_morphology.experiments.e30.e30_samds as SAMDS  # noqa: E402
from cree_morphology.experiments.e28.e28_tok import load_payload  # noqa: E402

RES = ROOT / "results"
ALPHA_SAMPLE = 0.1          # prereg §C: Morfessor lattice temperature
K_MARGINAL = 8              # prereg §C: samples per word for P4
TRIGRAM_BUCKETS = 32768
TRIGRAM_DIM = 64

# name -> what is switched on.  `payload_arm` is the E31 arm whose frozen
# tokenizer this one uses; `plain` means E31's BpeLM class is used unchanged.
ARMS = {
    "bpe": dict(payload_arm="bpe", plain=True),
    "bpe_off": dict(payload_arm="bpe"),
    "bpe_morphpos": dict(payload_arm="bpe", side=True),
    "bpe_auxbound": dict(payload_arm="bpe", aux=True),
    "bpe_morphpos_aux": dict(payload_arm="bpe", side=True, aux=True),
    "bpe_charcomp": dict(payload_arm="bpe", charcomp=True),
    "bpe_morphpos_shuf": dict(payload_arm="bpe", side=True, shuffle=True),
    "bpe_fixed": dict(payload_arm="bpe", fixed=True),
    "samds": dict(payload_arm="samds"),
    "samds_fixed": dict(payload_arm="samds", fixed=True),
    "morf_canon": dict(payload_arm="morfessor"),
    "morf_samp_bestpath": dict(payload_arm="morfessor", sample_train=True),
    "morf_marg_is": dict(payload_arm="morfessor", sample_train=True,
                         marginal=True),
}

N_POS = 12          # 4 relation classes x 3 morpheme-length buckets
SPECIAL_POS = N_POS  # specials and (unused) padding class

_SAMDS = None


def samds_payload() -> dict:
    global _SAMDS
    if _SAMDS is None:
        _SAMDS = load_payload(RES / "e30_tokenizers" / "samds.json")
    return _SAMDS


def morf_payload() -> dict:
    return load_payload(RES / "e28_tokenizers" / "morfessor.json")


# tokeniser with side information
class Tok(L.Tok):
    """E31's tokeniser plus: per-piece morpheme class and boundary label."""

    def __init__(self, arm: str, rng: random.Random | None = None):
        if arm not in ARMS:
            raise SystemExit(f"unknown E32 arm {arm}")
        self.spec = ARMS[arm]
        self.e32_arm = arm
        super().__init__(self.spec["payload_arm"], rng=rng)
        self.morf_logp = morf_payload()["logp"] if "morf" in arm else None

    def pieces(self, word: str, sample: bool = False) -> list[str]:
        if sample and self.spec.get("sample_train"):
            return L.sample_unigram(word, self.morf_logp, ALPHA_SAMPLE,
                                    self.rng)
        return super().pieces(word, sample=False)

    def morphemes(self, word: str) -> list[str]:
        """Unsupervised SAMDS segmentation - the side-information source."""
        return SAMDS.encode_word(word, samds_payload())

    def side(self, word: str, pieces: list[str]) -> tuple[list[int], list[int]]:
        """(position class, boundary-at-start label) per piece.  12 classes."""
        spans, pos = [], 0
        for p in pieces:
            spans.append((pos, pos + len(p)))
            pos += len(p)
        # Morpheme spans in characters.
        mspans, at = [], 0
        for m in self.morphemes(word):
            mspans.append((at, at + len(m)))
            at += len(m)
        if not mspans:
            mspans = [(0, len(word))]
        classes, labels = [], []
        for (s, e) in spans:
            idx = 0
            for i, (ms, me) in enumerate(mspans):
                if ms <= s < me or (s == ms and s == me):
                    idx = i
                    break
            else:
                idx = len(mspans) - 1
            ms, me = mspans[idx]
            bucket = 0 if (me - ms) <= 2 else (1 if (me - ms) <= 4 else 2)
            start, end = (s <= ms), (e >= me)
            rel = 0 if (start and end) else (1 if start else (2 if end else 3))
            classes.append(rel * 3 + bucket)
            labels.append(int(s == ms and idx > 0))
        return classes, labels

    def encode_full(self, words, sample: bool = False, shuffle: bool = False,
                    rng: random.Random | None = None):
        """ids, chars, pos class, aux label - aligned, specials marked."""
        idx = self.index
        ids = [idx[L.BOS]]
        chars = [0]
        pos = [SPECIAL_POS]
        aux = [-100]
        for w in words:
            ids.append(idx[L.SPACE])
            chars.append(1)
            pos.append(SPECIAL_POS)
            aux.append(-100)
            ps = self.pieces(w, sample=sample)
            if self.spec.get("side"):
                cls, lab = self.side(w, ps)
            else:
                cls, lab = [SPECIAL_POS] * len(ps), [-100] * len(ps)
            if shuffle and self.spec.get("side") and ps:
                r = rng or self.rng
                r.shuffle(cls)
            for p, c, a in zip(ps, cls, lab):
                ids.append(idx.get(p, idx[L.SPACE]))
                chars.append(len(p))
                pos.append(c)
                aux.append(a)
        ids.append(idx[L.EOS])
        chars.append(0)
        pos.append(SPECIAL_POS)
        aux.append(-100)
        return ids, chars, pos, aux

    def char_trigrams(self, n: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """[vocab, n] bucket ids and [vocab] lengths, for the char composition."""
        table = torch.zeros((len(self.vocab), n), dtype=torch.long)
        lens = torch.zeros(len(self.vocab), dtype=torch.long)
        for i, tok in enumerate(self.vocab):
            s = f"<{tok}>" if len(tok) == 1 else tok
            grams = [s[k:k + 3] for k in range(max(0, len(s) - 2))] or [s]
            for j, g in enumerate(grams[:n]):
                h = 0
                for ch in g:
                    h = (h * 131 + ord(ch)) % TRIGRAM_BUCKETS
                table[i, j] = h
            lens[i] = min(len(grams), n)
        return table, lens


class E32LM(nn.Module):
    """E29's BPE LM with three optional additions, each independently off."""

    def __init__(self, vocab: int, d: int, ctx: int = L.CTX,
                 n_pos: int = N_POS + 1, side: bool = False, aux: bool = False,
                 charcomp: torch.Tensor | None = None, dropout: float = 0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.dropout = nn.Dropout(dropout)
        self.morph = nn.Embedding(n_pos, d) if side else None
        self.charproj = nn.Linear(TRIGRAM_DIM, d) if charcomp is not None else None
        if charcomp is not None:
            self.register_buffer("tri", charcomp[0])
            self.register_buffer("trilen", charcomp[1])
            self.tri_emb = nn.Embedding(TRIGRAM_BUCKETS, TRIGRAM_DIM)
        self.aux_head = nn.Linear(d, 1) if aux else None
        self.blocks = nn.ModuleList([M.Block(d) for _ in range(4)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def char_feat(self, units: torch.Tensor) -> torch.Tensor:
        tri = self.tri[units]                        # B,T,8
        mask = (torch.arange(tri.shape[-1], device=units.device)[None, None, :]
                < self.trilen[units][..., None]).float()
        e = self.tri_emb(tri) * mask[..., None]
        return self.charproj(e.sum(-2) / mask.sum(-1, keepdim=True).clamp(min=1))

    def embed(self, units: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        h = self.tok(units) + self.pos(
            torch.arange(units.shape[1], device=units.device))[None]
        if self.morph is not None and pos is not None:
            h = h + self.morph(pos)
        if self.charproj is not None:
            h = h + self.char_feat(units)
        return self.dropout(h)

    def forward(self, units, pos=None, aux=None):
        h = self.embed(units, pos)
        t = units.shape[1]
        mask = torch.triu(torch.full((t - 1, t - 1), float("-inf"),
                                     device=units.device), diagonal=1)
        for blk in self.blocks:
            h = blk(h, attn_mask=mask)
        logits = self.head(self.ln(h))
        return {"logits": logits, "h": h}


def build(arm: str, cfg: dict, seed: int, tok: Tok):
    """One model.  `bpe` uses E29's class unchanged; every other arm E32LM."""
    torch.manual_seed(seed)
    spec = ARMS[arm]
    if spec.get("plain"):
        m = M.BpeLM(vocab=len(tok.vocab), d=cfg["width"])
        m.dropout = nn.Dropout(cfg["dropout"])
        return m
    return E32LM(len(tok.vocab), cfg["width"],
                 side=bool(spec.get("side")), aux=bool(spec.get("aux")),
                 charcomp=tok.char_trigrams() if spec.get("charcomp") else None,
                 dropout=cfg["dropout"])


def embed_any(m, units, pos):
    if isinstance(m, E32LM):
        return m.embed(units, pos)
    h = m.tok(units) + m.pos(torch.arange(units.shape[1], device=units.device))[None]
    return m.dropout(h)


def lm_nll(m, units, pos=None):
    """Per-position NLL for targets units[:,1:], plus the hidden states."""
    h = embed_any(m, units, pos)
    t = units.shape[1]
    mask = torch.triu(torch.full((t, t), float("-inf"),
                                 device=units.device), diagonal=1)
    for blk in m.blocks:
        h = blk(h, attn_mask=mask)
    logits = m.head(m.ln(h))
    nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                          units[:, 1:].reshape(-1), reduction="none")
    return nll.reshape(units.shape[0], t - 1), h


# windows and scoring
def windows(ids, chars, pos, aux, ctx: int = L.CTX):
    step, start, n, out = ctx - 1, 0, len(ids), []
    while start < n - 1:
        end = min(start + ctx, n)
        out.append((ids[start:end], chars[start:end],
                    pos[start:end], aux[start:end]))
        if end >= n:
            break
        start += step
    return out


def windows_for(tok: Tok, sents, sample: bool = False, shuffle: bool = False):
    out = []
    for words in sents:
        ids, chars, pos, aux = tok.encode_full(words, sample=sample,
                                               shuffle=shuffle)
        out.extend(windows(ids, chars, pos, aux))
    return out


@torch.no_grad()
def score_stream(m, tok: Tok, words, device, batch: int = 32):
    """Per-target log-probability and characters, in stream order.

    Returns (logp, chars, word_spans).  `word_spans` gives, for each word of the
    sentence, the half-open target range that belongs to it (the `<space>` unit
    starts the word, as in E31's `item_bpc`), so per-word NLL exists.
    """
    ids, chars, pos, aux = tok.encode_full(words)
    wins = windows(ids, chars, pos, aux)
    logp, chs = [], []
    for start in range(0, len(wins), batch):
        part = wins[start:start + batch]
        width = max(len(w[0]) for w in part)
        u = torch.full((len(part), width), tok.index[L.PAD], dtype=torch.long,
                       device=device)
        p = torch.full_like(u, SPECIAL_POS)
        for k, (i_, _c, p_, _a) in enumerate(part):
            u[k, :len(i_)] = torch.tensor(i_, device=device)
            p[k, :len(p_)] = torch.tensor(p_, device=device)
        nll, _h = lm_nll(m, u, p)
        for k, (i_, c_, _p, _a) in enumerate(part):
            for j in range(len(i_) - 1):
                logp.append(-float(nll[k, j]))
                chs.append(c_[j + 1])
    # word spans over targets = positions 1.. of the encoded stream
    space = tok.index[L.SPACE]
    starts = [j for j, u in enumerate(ids[1:]) if u == space]
    spans = [(s, (starts[k + 1] if k + 1 < len(starts) else len(logp)))
             for k, s in enumerate(starts)]
    return logp, chs, spans


def word_bpc(logp, chs, spans):
    """Per-word bits/char from the arrays `score_stream` returns."""
    out = []
    for s, e in spans:
        nll = -sum(logp[s:e])
        c = sum(chs[s:e])
        out.append(None if c == 0 else nll * LOG2E / c)
    return out


# Morfessor lattice: exact segmentation probabilities and sampling
def lattice_logz(word: str, logp: dict, alpha: float = 1.0,
                 maxlen: int = 10) -> float:
    """log Σ_seg exp(alpha · Σ log p) over all segmentations of a word."""
    n = len(word)
    fwd = [-math.inf] * (n + 1)
    fwd[0] = 0.0
    for e in range(1, n + 1):
        terms = []
        for k in range(1, min(maxlen, e) + 1):
            lp = logp.get(word[e - k:e])
            if lp is not None and fwd[e - k] != -math.inf:
                terms.append(fwd[e - k] + alpha * lp)
        if terms:
            mx = max(terms)
            fwd[e] = mx + math.log(sum(math.exp(t - mx) for t in terms))
    return fwd[n]


def seg_score(seg: list[str], logp: dict) -> float:
    tot = 0.0
    for p in seg:
        lp = logp.get(p)
        if lp is None:
            return -math.inf
        tot += lp
    return tot


def sample_seg(word: str, logp: dict, alpha: float, rng: random.Random) -> list[str]:
    return L.sample_unigram(word, logp, alpha, rng)
