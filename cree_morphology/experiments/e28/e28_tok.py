"""Shared tokenizers for E28.  No FST, dictionary or human key is used here.

A payload is a JSON dict with `kind` and `pieces` plus the kind-specific fields:
`logp` (unigram-family), `prefix`/`stem`/`suffix` (position), or
`stems`/`suffixes` (paradigm).  Every payload has exactly 1024 non-special
pieces, including the observed alphabet.
"""
from __future__ import annotations

import collections
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = ROOT / "results" / "e28_tokenizers"
BUDGET = 1024
MAXLEN = 10


def load_payload(path: Path) -> dict:
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    p["_set"] = set(p["pieces"])
    return p


# Greedy and Viterbi

def greedy(word: str, pieces: set[str], maxlen: int = MAXLEN) -> list[str]:
    out, i = [], 0
    while i < len(word):
        for n in range(min(maxlen, len(word) - i), 0, -1):
            cand = word[i:i + n]
            if cand in pieces:
                out.append(cand)
                i += n
                break
        else:
            out.append(word[i])
            i += 1
    return out


def viterbi(word: str, logp: dict[str, float], maxlen: int = MAXLEN) -> list[str]:
    n = len(word)
    best = [(-1e30, -1, None)] * (n + 1)
    best[0] = (0.0, -1, None)
    for i in range(n):
        if best[i][0] <= -1e29:
            continue
        for k in range(1, min(maxlen, n - i) + 1):
            p = word[i:i + k]
            lp = logp.get(p)
            if lp is None:
                continue
            val = best[i][0] + lp
            if val > best[i + k][0]:
                best[i + k] = (val, i, p)
    if best[n][1] < 0:
        return greedy(word, set(logp), maxlen)
    out, i = [], n
    while i > 0:
        out.append(best[i][2])
        i = best[i][1]
    return out[::-1]


# Position-aware DP: prefix* stem suffix*

def position_segment(word: str, prefix: dict[str, float], stem: dict[str, float],
                     suffix: dict[str, float]) -> list[str]:
    n = len(word)
    # State: (pos, phase), with phase 0 for prefix, 1 for stem, 2 for suffix.
    best = {}
    best[(0, 0)] = (0.0, None, None)
    for i in range(n):
        for phase in (0, 1, 2):
            key = (i, phase)
            if key not in best:
                continue
            base = best[key][0]
            if phase == 0:
                for k in range(1, min(MAXLEN, n - i) + 1):
                    p = word[i:i + k]
                    if p in prefix:
                        nk = (i + k, 0)
                        val = base + prefix[p]
                        if nk not in best or val > best[nk][0]:
                            best[nk] = (val, key, p)
                    if p in stem:
                        nk = (i + k, 1)
                        val = base + stem[p]
                        if nk not in best or val > best[nk][0]:
                            best[nk] = (val, key, p)
            elif phase == 1:
                for k in range(1, min(MAXLEN, n - i) + 1):
                    p = word[i:i + k]
                    if p in stem:
                        nk = (i + k, 1)
                        val = base + stem[p]
                        if nk not in best or val > best[nk][0]:
                            best[nk] = (val, key, p)
                    if p in suffix:
                        nk = (i + k, 2)
                        val = base + suffix[p]
                        if nk not in best or val > best[nk][0]:
                            best[nk] = (val, key, p)
            else:
                for k in range(1, min(MAXLEN, n - i) + 1):
                    p = word[i:i + k]
                    if p in suffix:
                        nk = (i + k, 2)
                        val = base + suffix[p]
                        if nk not in best or val > best[nk][0]:
                            best[nk] = (val, key, p)
    ends = [k for k in ((n, 0), (n, 1), (n, 2)) if k in best]
    if not ends:
        return greedy(word, set(prefix) | set(stem) | set(suffix))
    end = max(ends, key=lambda k: best[k][0])
    out, cur = [], end
    while cur is not None and best[cur][1] is not None:
        out.append(best[cur][2])
        cur = best[cur][1]
    return out[::-1]


# Paradigm DP: stem suffix*

def paradigm_segment(word: str, stems: dict[str, float], suffixes: dict[str, float]) -> list[str]:
    n = len(word)
    best = {}
    best[(0, 0)] = (0.0, None, None)
    for i in range(n):
        for phase in (0, 1):
            key = (i, phase)
            if key not in best:
                continue
            base = best[key][0]
            if phase == 0:
                for k in range(1, min(MAXLEN, n - i) + 1):
                    p = word[i:i + k]
                    if p in stems:
                        nk = (i + k, 1)
                        val = base + stems[p]
                        if nk not in best or val > best[nk][0]:
                            best[nk] = (val, key, p)
            for k in range(1, min(MAXLEN, n - i) + 1):
                p = word[i:i + k]
                if p in suffixes:
                    nk = (i + k, 1)
                    val = base + suffixes[p]
                    if nk not in best or val > best[nk][0]:
                        best[nk] = (val, key, p)
    ends = [k for k in ((n, 0), (n, 1)) if k in best]
    if not ends:
        return greedy(word, set(stems) | set(suffixes))
    out, cur = [], max(ends, key=lambda k: best[k][0])
    while cur is not None and best[cur][1] is not None:
        out.append(best[cur][2])
        cur = best[cur][1]
    return out[::-1]


# Dispatch

def segment(word: str, p: dict) -> list[str]:
    kind = p["kind"]
    if kind in ("bpe", "barrier_unigram"):
        return greedy(word, p.get("_set") or set(p["pieces"]))
    if kind in ("unigram", "morfessor", "induced_fert", "unigram_sample"):
        return viterbi(word, p["logp"])
    if kind == "position":
        return position_segment(word, p["prefix"], p["stem"], p["suffix"])
    if kind == "paradigm":
        return paradigm_segment(word, p["stems"], p["suffixes"])
    raise ValueError(kind)


# Unigram sampling (B4)

def sample_unigram(word: str, logp: dict[str, float], alpha: float,
                   rng: random.Random, maxlen: int = MAXLEN) -> list[str]:
    """Sample a segmentation from p(segmentation | word) ∝ p(pieces)^alpha."""
    n = len(word)
    alpha = max(alpha, 1e-6)
    edges: list[list[tuple[int, str, float]]] = [[] for _ in range(n + 1)]
    for i in range(n):
        for k in range(1, min(maxlen, n - i) + 1):
            piece = word[i:i + k]
            lp = logp.get(piece)
            if lp is not None:
                edges[i + k].append((i, piece, lp * alpha))
    # Forward log-sum
    fwd = [-1e30] * (n + 1)
    fwd[0] = 0.0
    for j in range(1, n + 1):
        vals = [fwd[i] + lp for i, _p, lp in edges[j]]
        if vals:
            m = max(vals)
            fwd[j] = m + math.log(sum(math.exp(v - m) for v in vals))
    if fwd[n] <= -1e29:
        return greedy(word, set(logp))
    # Backward sampling
    out, j = [], n
    while j > 0:
        cand = [(i, p, fwd[i] + lp) for i, p, lp in edges[j]]
        m = max(v for _i, _p, v in cand)
        weights = [math.exp(v - m) for _i, _p, v in cand]
        r = rng.random() * sum(weights)
        acc = 0.0
        for (i, p, _v), w in zip(cand, weights):
            acc += w
            if r <= acc:
                out.append(p)
                j = i
                break
    return out[::-1]


# Build helpers

def alphabet_of(types: collections.Counter) -> list[str]:
    chars = sorted({c for w in types for c in w})
    return chars


def fit_budget(alphabet: list[str], candidates: list[tuple[str, float]],
               budget: int = BUDGET) -> list[str]:
    """Exactly `budget` unique pieces, alphabet first, then candidates by score."""
    out = list(dict.fromkeys(alphabet))
    seen = set(out)
    for piece, _score in candidates:
        if len(out) >= budget:
            break
        if piece and piece not in seen:
            out.append(piece)
            seen.add(piece)
    if len(out) < budget:
        raise ValueError(f"only {len(out)} pieces, need {budget}")
    return out[:budget]


def logcounts(counter: collections.Counter, floor: float = 1e-9) -> dict[str, float]:
    total = sum(counter.values()) or 1.0
    return {p: math.log(max(c, floor) / total) for p, c in counter.items()}
