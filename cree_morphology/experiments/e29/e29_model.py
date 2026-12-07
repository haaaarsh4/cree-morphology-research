"""E29: the learned dynamic chunker and its character-decoder LM.

Owner-built, dictionary-free.  Nothing here reads an FST, a lexicon or the human
morpheme key: the models see characters and nothing else.  The FST and the key
are used only for scoring in `e29_run.py` and `e29_splits.py`.

The design in one paragraph.  A causal character encoder turns the 640-character
window into per-position states ``h_t`` and a boundary logit ``s_t``.  Cuts are
forced at word ends and *learned* at optional positions; a chunk's vector is the
mean of the encoder states it covers, and a 4-block transformer reads those chunk
vectors **shifted by one chunk**, so the context state ``c_k`` used to predict
chunk k is built only from chunks before it.  A single-block character decoder
then emits chunk k's characters from ``c_k`` plus the characters of chunk k
already emitted.  The decision "cut after t" is taken *after* x_t has been
scored, and it only ever affects later chunks - which is what makes the model
strictly predictive rather than an autoencoder with a lookahead.

Shapes are *not* duplicated from `cree_morphology/experiments/e29/e29_budget.py` by hand: this module imports
the arm table and the decoder-width solver from it, so a budget table and a model
cannot drift apart.  `tests/test_e29.py` re-checks the resulting counts against
the recorded JSON anyway.

Two implementation notes, both recorded before any run:

* ``q_type`` for the MDL term uses a 4,096-bucket rolling-hash table rather than
  a string-keyed dict.  Identical chunk strings always hash to the same bucket,
  so this is a genuine (if collision-merged) type-frequency table, and it is
  differentiable/vectorisable; the realised-chunk collision rate is reported.
* ``q_char`` is a buffer updated by exponential moving average during training,
  treated as a constant by autograd, so the only gradient path through ``L_code``
  is the boundary distribution - as registered.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e29.e29_budget import (ARMS, CHAR_EMB, CHAR_WINDOW, DEC_MAX, N_HEAD,  # noqa: E402
                        N_LAYER, PARETO, V_CHAR, V_DEC, ctx_for,
                        solve_bpe_width, solve_decoder_width)

ALPHABET = "'-abcdefghijklmnopqrstuvwxyzâêîôûāēīōŭ"
BOS, EOS, PAD, SPACE, UNK = "<s>", "</s>", "<p>", "▁", "<unk>"
END = "<end>"
BYTES = [BOS, EOS, PAD, SPACE, UNK] + list(ALPHABET)      # index 0..42
assert len(BYTES) == V_CHAR, (len(BYTES), V_CHAR)
ID = {b: i for i, b in enumerate(BYTES)}
SPACE_ID = ID[SPACE]
END_ID = V_DEC - 1                                        # 43
PAD_CHAR = ID[PAD]

HASH_BASE = 1000003
HASH_MOD = 2 ** 61 - 1
TYPE_BUCKETS = 4096
TYPE_ALPHA = 0.5
Q_TYPE_WEIGHT = 0.7


# Modules
class Block(nn.Module):
    """Pre-norm block; same construction as `TinyLM`'s block in e28_lm.py."""

    def __init__(self, d: int, heads: int = N_HEAD):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask,
                         key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class CharEncoder(nn.Module):
    """Causal character encoder plus boundary head.  Left padding only."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V_CHAR, CHAR_EMB)
        self.conv1 = nn.Conv1d(CHAR_EMB, CHAR_EMB, 5)
        self.conv2 = nn.Conv1d(CHAR_EMB, CHAR_EMB, 5)
        self.head = nn.Linear(CHAR_EMB, 1)

    def forward(self, chars):
        x = self.emb(chars).transpose(1, 2)                  # (B,64,T)
        x = F.pad(x, (4, 0))
        x = F.gelu(self.conv1(x))
        x = F.pad(x, (4, 0))
        x = F.gelu(self.conv2(x))
        h = x.transpose(1, 2)                                # (B,T,64)
        return h, self.head(h).squeeze(-1)                   # (B,T,64), (B,T)


class LengthOracle(nn.Module):
    """Control arm only: the true length of the current word, at every position."""

    def __init__(self, d: int):
        super().__init__()
        self.emb = nn.Embedding(17, d)

    def forward(self, word_len):                              # (B,T) in 0..16
        return self.emb(word_len.clamp(max=16))


class UnitStack(nn.Module):
    """Chunk transformer: pooled chunk vectors in, per-chunk context out."""

    def __init__(self, d: int, ctx: int):
        super().__init__()
        self.proj = nn.Linear(CHAR_EMB, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(d)

    def forward(self, v, pad_mask):
        n = v.shape[1]
        h = self.proj(v) + self.pos(torch.arange(n, device=v.device))[None]
        mask = torch.triu(torch.full((n, n), float("-inf"), device=v.device),
                          diagonal=1)
        kpm = torch.where(pad_mask, -1e30, 0.0)
        for b in self.blocks:
            h = b(h, attn_mask=mask, key_padding_mask=kpm)
        return self.ln(h)


class CharDecoder(nn.Module):
    """One causal block over a chunk's ≤16 within-chunk slots."""

    def __init__(self, d: int, h: int):
        super().__init__()
        self.inp = nn.Linear(d + CHAR_EMB, h)
        self.pos = nn.Embedding(DEC_MAX + 1, h)
        self.blocks = nn.ModuleList([Block(h) for _ in range(1)])
        self.out = nn.Linear(h, V_DEC)

    def forward(self, ctx, char_emb, valid):
        """ctx (B,C,d) broadcast over slots; char_emb (B,C,S,64); valid (B,C,S)."""
        b, c, s = valid.shape
        x = torch.cat([ctx[:, :, None, :].expand(b, c, s, ctx.shape[-1]),
                       char_emb], dim=-1)
        x = self.inp(x) + self.pos(torch.arange(s, device=x.device))[None, None]
        x = x.reshape(b * c, s, -1)
        mask = torch.triu(torch.full((s, s), float("-inf"), device=x.device),
                          diagonal=1)
        kpm = torch.where(valid.reshape(b * c, s), 0.0, -1e30)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask, key_padding_mask=kpm)
        return self.out(x).reshape(b, c, s, V_DEC)


# Segmentation
def word_masks(word_id, row_len, t=None):
    """Inside-row, word-end, optional-cut and within-word-index masks."""
    t = word_id.shape[1] if t is None else t
    ar = torch.arange(t, device=word_id.device)[None, :]
    inside = ar < row_len[:, None]
    last = ar == (row_len[:, None] - 1)
    word_end = torch.zeros_like(inside)
    word_end[:, :-1] = (word_id[:, :-1] >= 0) & (word_id[:, 1:] != word_id[:, :-1])
    word_end = word_end | last
    optional = inside & ~word_end
    is_start = torch.zeros_like(inside)
    is_start[:, 0] = True
    is_start[:, 1:] = inside[:, 1:] & (word_id[:, 1:] != word_id[:, :-1])
    idx_in_word = ar - torch.cummax(
        torch.where(is_start, ar, torch.full_like(ar, -1)), dim=1).values
    return inside, word_end, optional, idx_in_word


def forced_cuts(word_end, optional, idx_in_word):
    """Cuts that no arm may decline: every word end, and every 16th character.

    The cap keeps a chunk inside the decoder's ``DEC_MAX`` slots, so no
    character is ever dropped from the likelihood.  Cuts are counted; they are
    not optional decisions and carry no bits.
    """
    long_word = (idx_in_word % DEC_MAX == DEC_MAX - 1) & optional
    return word_end | long_word


def causal_cuts(sigma, optional, tau):
    """Cut after t iff sigma_t >= tau.  Uses s_t only, so x_{<=t} only."""
    return (sigma >= tau) & optional


def stride_cuts(optional, row_len, stride=4, intra_word_idx=None):
    """Fixed rate, fixed placement: every `stride`-th character inside a word."""
    return (intra_word_idx % stride == 0) & (intra_word_idx > 0) & optional


def topk_cuts(sigma, optional, word_id, rate):
    """Learned placement only: top-k positions of each word, k fixed by rate.

    Deliberately leaky: the ranking uses sigma over the *whole* word, so a
    boundary at t depends on characters after t.  Registered as the ablation
    expected to fail the future-leakage test.

    ``k = round(n_optional * rate)`` with ``rate`` the same optional-cut rate the
    causal arm targets, so the two arms differ in *how* a position is chosen and
    not in how many are chosen.  (The prereg's first draft wrote
    ``round(len/r) - 1``, which places zero optional cuts in any word shorter
    than r and degenerates to whole-word units at r=5; that was found by the
    leakage test before any run and replaced by the rate-matched form.)
    """
    cut = torch.zeros_like(optional)
    n_words = int(word_id.max()) + 1 if word_id.numel() else 0
    for w in range(n_words):
        sel = word_id == w
        if not bool(sel.any()):
            continue
        idx = sel.nonzero(as_tuple=False)          # (n,2)
        cand = sigma[sel].masked_fill(~optional[sel], float("-inf"))
        n_opt = int(optional[sel].sum())
        if n_opt == 0:
            continue
        k = int(round(n_opt * rate))
        k = min(max(k, 0), n_opt)
        if k <= 0:
            continue
        keep = torch.topk(cand, k).indices
        rows = torch.zeros(cand.shape[0], dtype=torch.bool, device=cand.device)
        rows[keep] = True
        cut[idx[rows, 0], idx[rows, 1]] = True
    return cut


def assemble(cut, row_len):
    """Cut mask -> chunk ids, chunk lengths, chunk start positions.

    ``cut[b,t]`` means "a chunk ends at t".  Every row's last position ends a
    chunk.  Returns ``chunk_id`` (B,T) with -1 outside the row, ``lens`` (B,C)
    and ``starts`` (B,C), C = max chunks in the batch.
    """
    b, t = cut.shape
    ar = torch.arange(t, device=cut.device)
    inside = ar[None, :] < row_len[:, None]
    cut = cut & inside
    cut = cut | (ar[None, :] == (row_len[:, None] - 1))
    start = torch.zeros_like(cut)
    start[:, 0] = True
    start[:, 1:] = cut[:, :-1]
    start = start & inside
    chunk_id = torch.cumsum(start.long(), dim=1) - 1
    chunk_id = chunk_id.masked_fill(~inside, -1)
    n_chunks = int(chunk_id.max()) + 1
    lens = torch.zeros((b, n_chunks), dtype=torch.long, device=cut.device)
    flat = chunk_id.clamp(min=0)
    lens.scatter_add_(1, flat, inside.long())
    big = torch.full_like(chunk_id, t)
    first = torch.where(start, ar[None, :].expand(b, t), big)
    starts = torch.sort(first, dim=1).values[:, :n_chunks]
    return chunk_id, lens, starts


def chunk_matrix(chars, chunk_id, lens, starts):
    """Slot tensors for the batched char decoder.

    Slot j of chunk k holds the chunk's j-th character; slot ``lens`` holds
    ``<end>``.  The *input* character of slot j is the previous character, so
    slot 0 sees no character (a zero vector) - never its own target.
    """
    b, t = chars.shape
    c = lens.shape[1]
    slots = DEC_MAX + 1
    pos = starts[:, :, None] + torch.arange(slots, device=chars.device)
    valid = torch.arange(slots, device=chars.device)[None, None, :] < \
        (lens[:, :, None] + 1)
    safe = pos.clamp(0, t - 1)
    char_at = torch.gather(chars[:, None, :].expand(b, c, t), 2, safe)
    is_end = torch.arange(slots, device=chars.device)[None, None, :] == \
        lens[:, :, None]
    target = torch.where(is_end, torch.full_like(char_at, END_ID), char_at)
    target = torch.where(valid, target, torch.full_like(target, -100))
    prev_safe = (pos - 1).clamp(0, t - 1)
    prev = torch.gather(chars[:, None, :].expand(b, c, t), 2, prev_safe)
    has_prev = (torch.arange(slots, device=chars.device)[None, None, :] >= 1) & \
        (torch.arange(slots, device=chars.device)[None, None, :] <= lens[:, :, None])
    prev = torch.where(has_prev, prev, torch.full_like(prev, PAD_CHAR))
    return target, prev, valid, is_end


def pool_chunks(h, sigma, chunk_id, lens, straight_through=True):
    """Mean encoder state per chunk, with the straight-through weight.

    The pooling weight of position t is ``1 + sigma_t - sigma_t.detach()``: value
    exactly 1 (so the mean is the true mean), gradient ``d/d sigma_t`` flowing to
    the boundary head.  With ``straight_through=False`` sigma is detached (the
    `e29_frozen` / `stride4` path).
    """
    b, t, e = h.shape
    c = lens.shape[1]
    inside = chunk_id >= 0
    idx = chunk_id.clamp(min=0)
    if straight_through and sigma is not None:
        w = 1.0 + sigma - sigma.detach()
    else:
        w = torch.ones_like(h[..., 0])
    w = w * inside
    rows = torch.arange(b, device=h.device).repeat_interleave(t) * c
    flat_idx = (idx.reshape(-1).clamp(min=0) + rows).clamp(max=b * c - 1)
    out = torch.zeros((b * c, e), dtype=h.dtype, device=h.device)
    out.index_add_(0, flat_idx, (h * w[..., None]).reshape(b * t, e))
    out = out.reshape(b, c, e)
    denom = lens.to(h.dtype).clamp(min=1)
    return out / denom[..., None]


# MDL code table
class ChunkCodeTable:
    """4,096-bucket rolling-hash type table plus a character unigram.

    ``q(c) = 0.7 * q_type(c) + 0.3 * q_char(c)``; both are EMA estimates from the
    training stream only.  ``q_type`` is bucket-count based (identical strings
    hash identically), ``q_char`` is a product of smoothed character
    probabilities.
    """

    def __init__(self, device=None):
        self.device = device
        self.counts = torch.zeros(TYPE_BUCKETS, dtype=torch.float64)
        self.total = 0.0
        self.char_counts = torch.ones(V_CHAR, dtype=torch.float64)
        self.char_total = float(V_CHAR)
        self.collisions = {"strings": 0, "buckets": 0}

    def observe(self, strings):
        with torch.no_grad():
            for s in strings:
                if not s:
                    continue
                self.counts[self._hash(s)] += 1.0
                self.total += 1.0
                for ch in s:
                    self.char_counts[ID.get(ch, ID[UNK])] += 1.0
                    self.char_total += 1.0
            self.counts.mul_(0.9)
            self.total *= 0.9
            self.char_counts.mul_(0.9)
            self.char_total *= 0.9

    @staticmethod
    def _hash(s: str) -> int:
        h = 0
        for ch in s:
            h = (h * HASH_BASE + ID.get(ch, ID[UNK])) % HASH_MOD
        return h % TYPE_BUCKETS

    def char_logprob(self):
        p = self.char_counts / self.char_total
        return torch.log(p).to(self.device)

    def type_logprob(self, bucket):
        p = (self.counts[bucket] + TYPE_ALPHA) / (self.total + TYPE_ALPHA * TYPE_BUCKETS)
        return torch.log(p)

    def log_q(self, span_strings, char_logprobs):
        """log q for given chunk strings (list) and their per-char log probs."""
        if not span_strings:
            return torch.zeros(0, device=self.device)
        type_lp = torch.stack([self.type_logprob(self._hash(s))
                               for s in span_strings]).float()
        char_lp = torch.tensor([sum(char_logprobs[ID.get(ch, ID[UNK])]
                                    for ch in s) for s in span_strings])
        q = Q_TYPE_WEIGHT * type_lp.exp() + (1 - Q_TYPE_WEIGHT) * char_lp.exp()
        return torch.log(q.clamp(min=1e-9))


def code_log_z(char_rows, sigma_rows, log_q, valid_rows):
    """log Z of the segmentation DP, as an (n, w+1) matrix.

    ``log_z[i, e]`` depends only on positions ``< e``, so a batch padded to a
    common width is exact at every word's **own** length: reading column
    ``lens[i]`` gives that word's free energy and never touches the padding.
    This is what lets the code term be one batched DP instead of one per word.
    """
    n, w = char_rows.shape
    dev = char_rows.device
    log_z = torch.zeros((n, w + 1), device=dev)
    one_minus = torch.log((1.0 - sigma_rows).clamp(min=1e-6))
    cum_nostop = torch.zeros((n, w + 1), device=dev)
    cum_nostop[:, 1:] = torch.cumsum(one_minus, dim=1)
    log_cut = torch.log(sigma_rows.clamp(min=1e-6))
    for e in range(1, w + 1):
        terms = []
        for L in range(1, min(DEC_MAX, e) + 1):
            s = e - L + 1                       # 1-indexed chunk start
            qterm = log_q[:, s - 1, e - 1]
            nostop = cum_nostop[:, e - 1] - cum_nostop[:, s - 1]
            cut = log_cut[:, s - 2] if s >= 2 else torch.zeros(n, device=dev)
            terms.append(log_z[:, s - 1] + qterm + nostop + cut)
        log_z[:, e] = torch.logsumexp(torch.stack(terms, dim=0), dim=0)
    return log_z


def code_free_energy(char_rows, sigma_rows, log_q, valid_rows, max_len=40):
    """-log Z over segmentations of each word, in log space.

    ``Z = sum over segmentations of P(cuts) * prod_chunks q(chunk)``.  Because
    ``q <= 1`` and the cut probabilities sum to 1 over segmentations, ``-log Z``
    is a non-negative free energy; when the boundary distribution is confident it
    collapses to the realised two-part code length.  Gradient flows through
    ``sigma`` only (``log_q`` is treated as a constant).
    """
    n, w = char_rows.shape
    neg = torch.full((n,), -1e30, device=char_rows.device)
    log_z = torch.zeros((n, w + 1), device=char_rows.device)
    log_z[:, 0] = 0.0
    one_minus = torch.log((1.0 - sigma_rows).clamp(min=1e-6))
    cum_nostop = torch.zeros((n, w + 1), device=char_rows.device)
    cum_nostop[:, 1:] = torch.cumsum(one_minus, dim=1)
    log_cut = torch.log(sigma_rows.clamp(min=1e-6))
    for e in range(1, w + 1):
        terms = []
        for L in range(1, min(DEC_MAX, e) + 1):
            s = e - L + 1                       # 1-indexed chunk start
            if s < 1:
                continue
            qterm = log_q[:, s - 1, e - 1]
            nostop = cum_nostop[:, e - 1] - cum_nostop[:, s - 1]
            cut = log_cut[:, s - 2] if s >= 2 else torch.zeros(n, device=qterm.device)
            terms.append(log_z[:, s - 1] + qterm + nostop + cut)
        if terms:
            log_z[:, e] = torch.logsumexp(torch.stack(terms, dim=0), dim=0)
        else:
            log_z[:, e] = neg
    return -log_z[:, w]


# Language model
class ChunkLM(nn.Module):
    """Learned dynamic chunker + chunk-context transformer + char decoder."""

    def __init__(self, *, r=5.0, decode="causal", mdl=True, d=188,
                 unit_ctx=None, dec_h=None, straight_through=True,
                 beta=1.0, tau=0.5, forced_rate=0.1212):
        super().__init__()
        unit_ctx = unit_ctx or ctx_for(r)
        self.r = r
        self.decode_mode = decode
        self.mdl = mdl
        self.straight_through = straight_through
        self.beta = beta
        self.tau = tau
        self.forced_rate = forced_rate
        self.encoder = CharEncoder()
        self.stack = UnitStack(d, unit_ctx)
        dec_h = dec_h or solve_decoder_width(
            sum(p.numel() for p in self.encoder.parameters())
            + sum(p.numel() for p in self.stack.parameters()))
        self.decoder = CharDecoder(d, dec_h)
        self.dec_h = dec_h
        self.d = d
        self.code = ChunkCodeTable()
        self.register_buffer("char_logp", torch.zeros(V_CHAR), persistent=False)
        self._capped = False

    # Cut selection
    def cuts(self, sigma, optional, word_id, row_len, intra_word_idx, tau=None):
        if self.decode_mode == "causal" or self.decode_mode == "frozen":
            return causal_cuts(sigma, optional, self.tau if tau is None else tau)
        if self.decode_mode == "topk":
            rate = max(0.0, 1.0 / self.r - self.forced_rate)
            return topk_cuts(sigma, optional, word_id, rate)
        if self.decode_mode == "stride":
            return stride_cuts(optional, row_len, 4, intra_word_idx)
        raise ValueError(self.decode_mode)

    def forward(self, chars, word_id, word_len_at, row_len, tau=None):
        """chars (B,T) ids, word_id (B,T) >=0, word_len_at (B,T), row_len (B,)."""
        tau = self.tau if tau is None else tau
        b, t = chars.shape
        h, s = self.encoder(chars)
        sigma = torch.sigmoid(s)
        inside, word_end, optional, idx_in_word = word_masks(word_id, row_len, t)
        cut = self.cuts(sigma, optional, word_id, row_len, idx_in_word, tau)
        cut = (cut & optional) | forced_cuts(word_end, optional, idx_in_word)
        cut = self._cap_cuts(cut, sigma, optional, word_end)
        chunk_id, lens, starts = assemble(cut, row_len)
        v = pool_chunks(h, sigma, chunk_id, lens, self.straight_through)

        # Chunk context: shift by one chunk, so c_k sees chunks < k only.
        c = v.shape[1]
        order = torch.arange(c, device=chars.device)[None, :]
        pad_mask = order >= (lens > 0).sum(1, keepdim=True)
        ctx_in = torch.zeros_like(v)
        ctx_in[:, 1:] = v[:, :-1]
        ctx = self.stack(ctx_in, pad_mask)

        target, prev, valid, is_end = chunk_matrix(chars, chunk_id, lens, starts)
        char_emb = self.encoder.emb(prev)
        logits = self.decoder(ctx, char_emb, valid)
        char_mask = valid & ~is_end
        nll_slot = F.cross_entropy(
            logits.reshape(-1, V_DEC), target.reshape(-1),
            ignore_index=-100, reduction="none").reshape(target.shape)
        char_loss_sum = (nll_slot * char_mask).sum()
        end_loss = (nll_slot * (valid & is_end)).sum()
        n_chars = char_mask.sum().clamp(min=1)

        # Rate control on optional positions. `mean_sigma` is what the loss
        # acts on (differentiable); `empirical_rate` is what was actually cut.
        p_opt = sigma[optional]
        mean_sigma = p_opt.mean() if p_opt.numel() else sigma.new_zeros(())
        empirical = cut.sum().to(sigma.dtype) / optional.sum().clamp(min=1)
        target_rate = max(0.0, 1.0 / self.r - self.forced_rate)
        rate_loss = self.beta * (mean_sigma - target_rate) ** 2

        code_loss = sigma.new_zeros(())
        if self.mdl:
            code_loss = self._code_loss(chars, sigma, word_id, row_len)

        return {"char_nll": nll_slot, "char_loss": char_loss_sum / n_chars,
                "end_loss": end_loss / lens.sum().clamp(min=1),
                "rate_loss": rate_loss, "code_loss": code_loss,
                "sigma": sigma, "cut": cut, "chunk_id": chunk_id, "lens": lens,
                "starts": starts, "optional": optional, "word_end": word_end,
                "mean_sigma": mean_sigma, "achieved_rate": empirical,
                "target_rate": target_rate,
                "n_chunks": (lens > 0).sum(), "logits": logits,
                "char_mask": char_mask, "n_chars": n_chars,
                "capped": self._capped}

    def _cap_cuts(self, cut, sigma, optional, word_end):
        """Drop the weakest optional cuts so no row exceeds the unit context.

        A run whose rate control fails can otherwise exceed ``unit_ctx`` and
        crash the position embedding.  Capping keeps the run alive and is
        reported through ``capped`` in the forward output; it never silently
        changes a run that stays inside the context.
        """
        cap = self.stack.pos.num_embeddings
        for i in range(cut.shape[0]):
            n_forced = int(word_end[i].sum())
            allowed = max(0, cap - 1 - n_forced)
            cand = optional[i] & cut[i]
            n_opt = int(cand.sum())
            if n_opt <= allowed:
                continue
            drop = n_opt - allowed
            weakest = torch.topk(torch.where(cand, sigma[i],
                                             torch.full_like(sigma[i], 1e9)),
                                 drop, largest=False).indices
            cut[i, weakest] = False
            self._capped = True
        return cut

    def _code_loss(self, chars, sigma, word_id, row_len):
        """Word-level free energy over segmentations (chunks never cross words)."""
        dev = chars.device
        flat_w = word_id.reshape(-1)
        # Padding carries word id 0, which is a real id, so `word_id >= 0` is
        # not enough: without the row-length mask every padded column joins the
        # batch's first word and the DP sees one 3,924-character word.
        inside = (torch.arange(chars.shape[1], device=dev)[None, :]
                  < row_len[:, None]).reshape(-1)
        ok = (flat_w >= 0) & inside
        if not bool(ok.any()):
            return sigma.new_zeros(())
        pos_all = torch.arange(chars.numel(), device=dev).reshape(chars.shape)
        ws_all = flat_w[ok]
        ps = pos_all.reshape(-1)[ok]
        order = torch.argsort(ws_all, stable=True)
        ws, ps = ws_all[order], ps[order]
        ar = torch.arange(ws.numel(), device=dev)
        new = torch.ones_like(ws, dtype=torch.bool)
        new[1:] = ws[1:] != ws[:-1]
        group = torch.cumsum(new.long(), dim=0) - 1
        n_words = int(new.sum())
        first = torch.cummax(torch.where(new, ar, torch.full_like(ar, -1)),
                             dim=0).values
        local = ar - first
        lens = torch.bincount(group, minlength=n_words)
        wmax = int(lens.max())
        rows = torch.full((n_words, wmax), PAD_CHAR, dtype=torch.long, device=dev)
        sig = torch.zeros((n_words, wmax), device=dev)
        rows[group, local] = chars.reshape(-1)[ok][order]
        sig[group, local] = sigma.reshape(-1)[ok][order]
        valid = torch.arange(wmax, device=dev)[None, :] < lens[:, None]
        rows = rows.masked_fill(~valid, PAD_CHAR)
        sig = sig.masked_fill(~valid, 0.0)

        # One batched DP, read at each word's own length. Padding to a common
        # width never contaminates a column at or below that word's length, so
        # this is exact, and it is one call instead of one per word (the
        # per-word DP dominated both the forward and the backward pass).
        log_z = code_log_z(rows, sig, self._span_logq(rows, valid), valid)
        ar = torch.arange(n_words, device=dev)
        lengths = lens.clamp(min=0, max=rows.shape[1])
        return -log_z[ar, lengths].mean()

    def _code_loss_slow(self, chars, sigma, word_id, row_len):
        vals = []
        for b in range(chars.shape[0]):
            for wid in word_id[b].unique():
                if int(wid) < 0:
                    continue
                sel = word_id[b] == wid
                row = chars[b][sel][None, :]
                sg = sigma[b][sel][None, :]
                v = torch.ones_like(row, dtype=torch.bool)
                log_q = self._span_logq(row, v)
                vals.append(code_free_energy(row, sg, log_q, v).mean())
        return torch.stack(vals).mean() if vals else sigma.new_zeros(())

    def _span_logq(self, rows, valid):
        """log q for every (start, end) span, by rolling hash + char cumsum."""
        n, w = rows.shape
        dev = rows.device
        char_lp = F.log_softmax(self.char_logp.to(dev), dim=0)
        clp = char_lp[rows] * valid
        cum_char = torch.cat([torch.zeros((n, 1), device=dev),
                             torch.cumsum(clp, dim=1)], dim=1)
        powers = torch.tensor([pow(HASH_BASE, i, HASH_MOD) for i in range(w + 1)],
                             dtype=torch.float64, device=dev)
        hh = torch.zeros((n, w + 1), dtype=torch.float64, device=dev)
        for i in range(w):
            hh[:, i + 1] = (hh[:, i] * HASH_BASE + rows[:, i].double()) % HASH_MOD
        lengths = torch.arange(w, device=dev)[None, :] - \
            torch.arange(w, device=dev)[:, None] + 1
        lengths = lengths.clamp(min=1)
        span_hash = (hh[:, 1:][:, None, :]
                     - hh[:, :-1][:, :, None] * powers[lengths][None]) % HASH_MOD
        buckets = (span_hash % TYPE_BUCKETS).long()
        type_p = (self.cree_morphology.counts.to(dev)[buckets] + TYPE_ALPHA) / \
            (self.cree_morphology.total + TYPE_ALPHA * TYPE_BUCKETS)
        char_span = cum_char[:, 1:][:, None, :] - cum_char[:, :-1][:, :, None]
        q = Q_TYPE_WEIGHT * type_p + (1 - Q_TYPE_WEIGHT) * char_span.exp()
        log_q = torch.log(q.clamp(min=1e-9))
        keep = (lengths <= DEC_MAX) & valid[:, None, :] & valid[:, :, None]
        return torch.where(keep, log_q, torch.zeros_like(log_q))

    def update_code(self, strings):
        self.cree_morphology.observe(strings)
        self.char_logp.copy_(self.cree_morphology.char_logprob().float())

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class CharLM(nn.Module):
    """No-chunking baseline: plain causal character transformer."""

    def __init__(self, d=192, ctx=CHAR_WINDOW, oracle=False):
        super().__init__()
        self.tok = nn.Embedding(V_CHAR, d)
        self.pos = nn.Embedding(ctx, d)
        self.oracle = LengthOracle(d) if oracle else None
        self.blocks = nn.ModuleList([Block(d) for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V_CHAR, bias=False)
        self.head.weight = self.tok.weight
        self.ctx = ctx

    def forward(self, chars, word_id=None, word_len_at=None, row_len=None, **kw):
        t = chars.shape[1]
        h = self.tok(chars) + self.pos(torch.arange(t, device=chars.device))[None]
        if self.oracle is not None:
            h = h + self.oracle(word_len_at)
        mask = torch.triu(torch.full((t, t), float("-inf"), device=chars.device),
                          diagonal=1)
        for b in self.blocks:
            h = b(h, attn_mask=mask)
        logits = self.head(self.ln(h))
        nll = F.cross_entropy(logits[:, :-1].reshape(-1, V_CHAR),
                              chars[:, 1:].reshape(-1), reduction="none")
        nll = torch.cat([nll.reshape(chars.shape[0], t - 1),
                         torch.zeros((chars.shape[0], 1), device=chars.device)], 1)
        return {"char_nll": nll, "char_loss": nll[:, :-1].mean(),
                "logits": logits}

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class BpeLM(nn.Module):
    """E28's shape, for the baseline and the length-oracle control."""

    def __init__(self, vocab=1028, d=188, ctx=128, oracle=False):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.oracle = LengthOracle(d) if oracle else None
        self.blocks = nn.ModuleList([Block(d) for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, units, word_id=None, word_len_at=None, row_len=None, **kw):
        t = units.shape[1]
        if t > self.pos.num_embeddings:
            raise ValueError(f"unit stream {t} exceeds BPE context {self.pos.num_embeddings}")
        h = self.tok(units) + self.pos(torch.arange(t, device=units.device))[None]
        if self.oracle is not None:
            h = h + self.oracle(word_len_at)
        mask = torch.triu(torch.full((t, t), float("-inf"), device=units.device),
                          diagonal=1)
        for b in self.blocks:
            h = b(h, attn_mask=mask)
        logits = self.head(self.ln(h))
        nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                              units[:, 1:].reshape(-1), reduction="none")
        nll = torch.cat([nll.reshape(units.shape[0], t - 1),
                         torch.zeros((units.shape[0], 1), device=units.device)], 1)
        return {"char_nll": nll, "char_loss": nll[:, :-1].mean(), "logits": logits}

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


# Encoding helper and arm factory
def encode_sentence(words):
    """Sentence -> (chars, word_id, word_len_at, row_len).  `▁` starts a word."""
    chars, wids, wlens = [], [], []
    for i, w in enumerate(words):
        ids = [SPACE_ID] + [ID.get(c, ID[UNK]) for c in w]
        chars.extend(ids)
        wids.extend([i] * len(ids))
        wlens.extend([len(w)] * len(ids))
    return (torch.tensor(chars, dtype=torch.long),
            torch.tensor(wids, dtype=torch.long),
            torch.tensor([min(x, 16) for x in wlens], dtype=torch.long),
            len(chars))


def batch_inputs(sentences, width=None):
    """List of word lists -> padded tensors with batch-unique word ids."""
    rows = [encode_sentence(s) for s in sentences]
    width = width or max(r[3] for r in rows)
    b = len(rows)
    chars = torch.full((b, width), PAD_CHAR, dtype=torch.long)
    wids = torch.zeros((b, width), dtype=torch.long)
    wlen = torch.zeros((b, width), dtype=torch.long)
    offset = 0
    for i, (c, w, l, n) in enumerate(rows):
        n = min(n, width)
        chars[i, :n] = c[:n]
        wids[i, :n] = w[:n] + offset
        wlen[i, :n] = l[:n]
        offset += (int(w[:n].max()) + 1) if n else 0
    return chars, wids, wlen, torch.tensor([min(r[3], width) for r in rows])


def build_arm(name, seed=None):
    """Instantiate one pre-registered arm with the budget-matched shapes."""
    if seed is not None:
        torch.manual_seed(seed)
    if name in ("bpe", "bpe_lenoracle"):
        return BpeLM(vocab=1028, oracle=name.endswith("lenoracle"))
    if name in ("char", "char_lenoracle"):
        return CharLM(192, CHAR_WINDOW, oracle=name.endswith("lenoracle"))
    if name in PARETO:
        d, _ = solve_bpe_width(PARETO[name])
        return BpeLM(vocab=PARETO[name], d=d)
    kind, d, ctx, r, extra = ARMS[name]
    mode = extra.get("decode", "stride" if kind == "stride" else "causal")
    mdl = name != "e29_nomdl"
    st = mode not in ("stride", "frozen")
    m = ChunkLM(r=r, decode=mode, mdl=mdl, d=d, unit_ctx=ctx,
                straight_through=st)
    if mode == "frozen":
        for p in m.encoder.parameters():
            p.requires_grad_(False)
        for p in m.encoder.head.parameters():
            p.requires_grad_(False)
    return m


@torch.no_grad()
def segment_words(model, words, tau=None, batch_size=4096):
    """Segment words with no future lookahead.  Returns list of chunk lists.

    Only the character encoder is run: a chunk boundary depends on characters
    alone, never on the LM, so this is the true segmentation path as well as a
    cheap one.  Each word is its own row, so nothing from another word can
    influence its cuts.
    """
    if not words:
        return []
    model.eval()
    out = []
    for start in range(0, len(words), batch_size):
        part = words[start:start + batch_size]
        chars, wids, _wlen, rl = batch_inputs([[w] for w in part])
        _h, s = model.encoder(chars)
        sigma = torch.sigmoid(s)
        _in, word_end, optional, idx = word_masks(wids, rl)
        cut = model.cuts(sigma, optional, wids, rl, idx, tau)
        cut = (cut & optional) | forced_cuts(word_end, optional, idx)
        cut = model._cap_cuts(cut, sigma, optional, word_end)
        for i, w in enumerate(part):
            pieces, cur = [], [SPACE]
            n = len(w) + 1
            for t in range(n):
                if t > 0:
                    cur.append(w[t - 1])
                if t == n - 1 or bool(cut[i, t]):
                    pieces.append("".join(cur))
                    cur = []
            out.append(pieces)
    return out
