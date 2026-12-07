"""E29 extra architectures: matched-budget LSTM/GRU and KN-style n-grams.

Nothing here was part of the frozen rev-5 grid.  These systems were registered as
`PENDING` (no implementation existed) and are added *after* the frozen runs, so
every number they produce is reported as an addition and logged in the
Deviations section, never folded into the m = 6 Holm family.

Two families
------------
``RnnLM``  a two-layer LSTM or GRU over **exactly BPE-1024's unit stream**, with
           the output embedding tied to the input embedding, and ``d_model``
           solved so the parameter count lands inside the same ±1 % band as the
           transformer arms.  Input units and targets are therefore identical to
           the `bpe` arm; only the sequence mixer differs.  That makes any
           difference an architecture difference, not a tokenizer difference.

``KNLM``   an interpolated absolute-discounting n-gram (the Kneser-Ney family
           without the continuation-count refinement, which is stated rather
           than glossed over) of order 5, over either BPE units
           (``ngram_units``) or whole words (``ngram_words``).  It is
           deterministic: there is no seed variance, so it is reported as a
           single fit with an item-level bootstrap and never as a seed-level
           test.
"""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e29.e29_budget import N_HEAD, REFERENCE, TOLERANCE, count  # noqa: E402

RNN_LAYERS = 2
DISCOUNT = 0.75
ORDER = 5


# LSTM and GRU
class RnnLM(nn.Module):
    """Two-layer LSTM or GRU over unit ids, output tied to the input embedding.

    Same interface as ``BpeLM``: ``forward(units) -> {"logits": ..., ...}``, with
    ``.tok`` as the embedding so the E29 scoring helpers (bits/char, word
    completion, word representations) work unchanged.
    """

    def __init__(self, kind: str = "lstm", vocab: int = 1028, d: int = 316,
                 layers: int = RNN_LAYERS, ctx: int = 128):
        super().__init__()
        assert kind in ("lstm", "gru"), kind
        self.kind = kind
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        rnn = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn(d, d, num_layers=layers, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, units, **kw):
        t = units.shape[1]
        if t > self.pos.num_embeddings:
            raise ValueError(f"unit stream {t} exceeds RNN context")
        x = self.tok(units) + self.pos(torch.arange(t, device=units.device))[None]
        h, _ = self.rnn(x)
        logits = self.head(self.ln(h))
        nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                              units[:, 1:].reshape(-1), reduction="none")
        nll = torch.cat([nll.reshape(units.shape[0], t - 1),
                         torch.zeros((units.shape[0], 1), device=units.device)], 1)
        return {"char_nll": nll, "char_loss": nll[:, :-1].mean(),
                "logits": logits}

    def param_count(self) -> int:
        return count(self)


def solve_rnn_width(kind: str, vocab: int = 1028, target: int = REFERENCE,
                    layers: int = RNN_LAYERS) -> tuple[int, int, float]:
    """Smallest-width multiple of N_HEAD inside the ±1 % band, nearest target.

    d_model is the only free shape knob once the layer count is fixed, so this is
    a search over multiples of 4 rather than arithmetic on paper.
    """
    best = None
    for d in range(64, 513, N_HEAD):
        total = count(RnnLM(kind, vocab, d, layers))
        delta = (total - target) / target
        if abs(delta) <= TOLERANCE and (best is None or abs(delta) < abs(best[2])):
            best = (d, total, delta)
    if best is None:
        # No width lands in the band: take the closest and report it, so a
        # budget miss is visible instead of being silently asserted away.
        d = min(range(64, 513, N_HEAD),
                key=lambda x: abs(count(RnnLM(kind, vocab, x, layers)) - target))
        total = count(RnnLM(kind, vocab, d, layers))
        best = (d, total, (total - target) / target)
    return best


def build_rnn(kind: str, seed: int | None = None) -> RnnLM:
    if seed is not None:
        torch.manual_seed(seed)
    d, _total, _delta = solve_rnn_width(kind)
    return RnnLM(kind, 1028, d)


# KN-style n-gram
class KNLM:
    """Interpolated absolute-discounting n-gram over integer symbols.

    ``p(x | h) = max(c(hx) - D, 0) / c(h) + D * n_types(h) / c(h) * p(x | h')``
    with the recursion bottoming out at the uniform distribution, ``D = 0.75``.
    ``p(x | h')`` is the lower-order estimate, so an unseen continuation is never
    zero.  This is the Kneser-Ney *backoff structure* with absolute instead of
    continuation counts; the label in the report says so.
    """

    def __init__(self, order: int = ORDER, discount: float = DISCOUNT,
                 vocab: int | None = None):
        self.order = order
        self.discount = discount
        self.vocab = vocab
        self.counts: list[dict[tuple, Counter]] = [dict() for _ in range(order)]
        self.totals: list[dict[tuple, int]] = [dict() for _ in range(order)]
        self._types: list[dict[tuple, int]] = [dict() for _ in range(order)]

    # Training
    def fit(self, sequences) -> "KNLM":
        order = self.order
        for seq in sequences:
            pad = [None] * (order - 1) + list(seq)
            for i in range(order - 1, len(pad)):
                sym = pad[i]
                for k in range(order):
                    j = i - k
                    if j < 0:
                        break
                    hist = tuple(pad[j:i])
                    if None in hist:
                        continue
                    tab = self.counts[k].setdefault(hist, Counter())
                    tab[sym] += 1
                    self.totals[k][hist] = self.totals[k].get(hist, 0) + 1
        for k in range(order):
            for hist, tab in self.counts[k].items():
                self._types[k][hist] = len(tab)
        return self

    # Scoring
    def logp(self, hist: tuple, sym: int) -> float:
        """log p(sym | hist), backing off one symbol at a time."""
        d = self.discount
        for k in range(min(self.order - 1, len(hist)), -1, -1):
            h = tuple(hist[len(hist) - k:]) if k else ()
            tab = self.counts[k].get(h)
            total = self.totals[k].get(h, 0)
            if not tab or not total:
                continue
            c = tab.get(sym, 0)
            n_types = self._types[k][h]
            p = max(c - d, 0.0) / total + d * n_types / total * self._lower(h, sym)
            if p > 0:
                return math.log(p)
        return math.log(self._lower(hist, sym))

    def _lower(self, hist: tuple, sym: int) -> float:
        """p(sym) with no context: smoothed unigram."""
        tab = self.counts[0].get((), None)
        v = float(self.vocab) if self.vocab else float(len(tab or {}) + 1)
        if not tab:
            return 1.0 / v
        total = self.totals[0].get((), 0)
        d = self.discount
        p = max(tab.get(sym, 0) - d, 0.0) / total + d * len(tab) / total * (1.0 / v)
        return p if p > 0 else 1.0 / v

    def next_dist(self, hist: tuple) -> dict[int, float]:
        """Full (normalised over seen symbols + a floor) next-symbol distribution."""
        dist: dict[int, float] = {}
        seen: set[int] = set()
        for k in range(min(self.order - 1, len(hist)), -1, -1):
            h = tuple(hist[len(hist) - k:]) if k else ()
            tab = self.counts[k].get(h)
            if tab:
                seen.update(tab)
        for sym in seen:
            p = math.exp(self.logp(hist, sym))
            if p > 0:
                dist[sym] = p
        z = sum(dist.values())
        if z <= 0:
            return dist
        return {k: v / z for k, v in dist.items()}
