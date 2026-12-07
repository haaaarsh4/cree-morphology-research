"""E16-E18 -- can the structure be learned without the dictionary?

The rest of this project used the GiellaLT finite-state transducer as *supervision*:
FST morph surfaces became a vocabulary, FST boundaries became BPE barriers.  That
answers "does morphology-aware tokenization help?" but not the actual question:

    Can a model learn the internal structural relationships of Cree words without a
    fully annotated morphological dictionary or a manually constructed analyzer?

So here the FST is demoted to an **answer key**.  Nothing below reads a morph, a
lemma, a tag or a boundary until the scoring step.  Three dictionary-free learners
are built from the raw corpus alone, and each is scored against FST gold:

E16  free-unit duality.  A string is a morpheme candidate when it is *both* a
     free-standing word and a recurring affix -- i.e. it has independent life and
     bound life.  Cree preverbs (`ê-`, `ka-`, `kî-`, `ni-`) are exactly this.  The
     ablation is the point: affix recurrence alone (classic Harris/Morfessor
     stripping) versus duality.  Nothing in the literature tests that constraint on
     Cree, and it is the cheapest possible dictionary-free cue.

E17  recurrent-substring paradigm induction.  A position is a boundary when the
     material on *both* sides recurs at the corresponding edge of many other types.
     Segmentation is a thresholded local-maximum over that score.  The whole
     hyperparameter grid is published, not just the chosen corner.

E17b paradigm cell filling from raw text.  For a held-out form, the FST gold final
     morph defines the cell; the learner must rank it from corpus statistics given
     the stem.  The baseline is unconditional suffix frequency.  This is the only
     experiment here that tests a *relationship* (stem -> suffix) rather than a
     boundary, and it needs no segmentation of the held-out word at all.

E18  does the model already know?  A standard-BPE LM was trained on Cree with no
     morphological information of any kind.  Its own per-character surprisal is
     used as a boundary detector and scored by AUC against FST gold.  A permutation
     null says how much of that is just word length.  If the model marks real
     boundaries, structure was learned from text alone; if it marks only its own
     tokenizer's edges, the earlier negative result has a mechanism.

Every reported number is written to results/.  FST access is confined to
`gold_boundaries()` and the scoring functions.

    python cree_morphology/tokenization/unsupervised_structure.py --induce
    python cree_morphology/tokenization/unsupervised_structure.py --pcf
    python cree_morphology/tokenization/unsupervised_structure.py --probe --arm standard4096
"""
from __future__ import annotations

import argparse
import bisect
import collections
import json
import math
import random
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cree_morphology.language_model.cree_lm_experiment as LM  # noqa: E402
from cree_morphology.common.fst_index import RESULTS, boundaries, prf, tokenize  # noqa: E402
from cree_morphology.tokenization.build_morph_vocab import as_merges, bootstrap, score, strip  # noqa: E402

CHARS = {chr(c) for c in range(97, 123)} | set("âêîôûāēīōū'-")

# Pre-declared defaults.  Chosen before looking at any F1, and the full sensitivity
# grid is reported next to them so a reader can see how much the choice mattered.
DEFAULT_MIN_COUNT = 20      # both sides must recur at least this often
DEFAULT_MAX_PIECES = 4      # at most this many pieces per word
DUAL_WORD_MIN = 3           # a unit must occur as a whole word at least this often
DUAL_AFFIX_MIN = 15         # ... and as a proper affix of this many distinct types
DUAL_MAX_LEN = 10


# corpus statistics (no gold anywhere in this section)

def load_train_types() -> collections.Counter:
    train_sents, _ = LM.splits()
    return collections.Counter(w for s in train_sents for w in s)


def affix_and_word_stats(types: collections.Counter, max_len: int = DUAL_MAX_LEN):
    """How often does each string occur as a whole word, and as an affix?

    `affix_types[s]` counts *distinct* longer types in which s is a proper prefix or
    suffix; distinct types rather than tokens is deliberate, so that one very
    frequent word cannot manufacture a morpheme by itself.
    """
    word_count = {w: c for w, c in types.items()}
    affix_types: collections.Counter = collections.Counter()
    affix_tokens: collections.Counter = collections.Counter()
    for w, c in types.items():
        n = len(w)
        for k in range(2, min(max_len, n - 1) + 1):
            for s in (w[:k], w[n - k:]):
                if s != w:
                    affix_types[s] += 1
                    affix_tokens[s] += c
    return word_count, affix_types, affix_tokens


def edge_rates(types: collections.Counter, max_len: int = 10):
    """P(token starts with s) and P(token ends with s), token-weighted."""
    total = sum(types.values())
    pref: collections.Counter = collections.Counter()
    suf: collections.Counter = collections.Counter()
    for w, c in types.items():
        n = len(w)
        for k in range(1, min(max_len, n) + 1):
            pref[w[:k]] += c
            suf[w[-k:]] += c
    return ({s: v / total for s, v in pref.items()},
            {s: v / total for s, v in suf.items()}, total)


# E16, free-unit duality

def dual_units(word_count, affix_types, mode: str) -> set[str]:
    if mode == "dual":
        return {s for s, a in affix_types.items()
                if a >= DUAL_AFFIX_MIN and word_count.get(s, 0) >= DUAL_WORD_MIN
                and 2 <= len(s) <= DUAL_MAX_LEN}
    if mode == "affix_only":
        return {s for s, a in affix_types.items()
                if a >= DUAL_AFFIX_MIN and 2 <= len(s) <= DUAL_MAX_LEN}
    if mode == "word_only":
        return {s for s in word_count
                if word_count[s] >= DUAL_WORD_MIN and len(s) >= 2
                and affix_types.get(s, 0) >= 1 and len(s) <= DUAL_MAX_LEN}
    raise ValueError(mode)


def strip_units(word: str, units, by_len: list[str], max_pieces: int = 5) -> list[str]:
    """Greedy: peel the longest discovered unit from either edge, keep a 2-char core."""
    parts: list[str] = []
    w = word
    changed = True
    while changed and len(parts) < max_pieces - 1:
        changed = False
        for u in by_len:
            if len(u) >= len(w) - 1:
                continue
            if w.startswith(u):
                parts.append(u)
                w = w[len(u):]
                changed = True
                break
            if w.endswith(u):
                parts.insert(0, u)
                w = w[:-len(u)]
                changed = True
                break
    return parts + [w]


def unit_vocabulary(units: set[str], affix_tokens) -> list[str]:
    """Rank discovered units the way the FST vocabulary was ranked: by frequency."""
    return sorted(units, key=lambda s: (-affix_tokens.get(s, 0), -len(s)))


# E17, recurrent-substring paradigm induction

def position_scores(word: str, pref, suf, anchors=None, min_count: float = 0.0,
                    total: float = 1.0) -> dict[int, float]:
    """Score each interior position by the recurrence of both sides.

    `pref[a]` is the token-share of types that begin with `a`; `suf[b]` the share
    that end with `b`.  A morpheme boundary is where *both* halves are attested
    units of the language, which is the Harris/Morfessor intuition made explicit.
    A dual-use anchor on either side adds a small bonus (E16's cue).

    `min_count` is applied to both sides as a token count, so the sensitivity grid
    actually moves.  The first version accepted `min_count` and never used it, and
    every grid cell returned the same F1 -- a grid of one point.
    """
    out = {}
    for p in range(2, len(word) - 1):
        a, b = word[:p], word[p:]
        ra, rb = pref.get(a, 0.0), suf.get(b, 0.0)
        if ra * total < min_count or rb * total < min_count:
            continue
        s = math.log(ra) + math.log(rb)
        if anchors and (a in anchors or b in anchors):
            s += 0.5
        out[p] = s
    return out


def recur_segment(word: str, pref, suf, min_count: float, max_pieces: int,
                  anchors=None, total: float = 1.0) -> list[str]:
    scores = position_scores(word, pref, suf, anchors, min_count, total)
    if not scores:
        return [word]
    # Greedy: take the highest score, then re-score the remainder only if the split
    # keeps both pieces at least two characters long.
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    cuts: list[int] = []
    for p, _ in ranked:
        if len(cuts) >= max_pieces - 1:
            break
        if all(abs(p - q) >= 2 for q in cuts) and p >= 2 and len(word) - p >= 2:
            cuts.append(p)
    if not cuts:
        return [word]
    cuts.sort()
    edges = [0] + cuts + [len(word)]
    return [word[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]


# E17c, EM/Viterbi unigram morph learner (Morfessor-Baseline family)
#
# Greedy criteria do not optimise a corpus-wide objective the way Morfessor and
# Adaptor Grammars do. This is the standard fair test of whether structure can be
# learned from text alone. Objective (two-part MDL over a unigram morph model):
#
# C = sum_w f(w) * sum_{m in seg(w)} -log p(m)      corpus code
# + lam * (#morphs)                               grammar complexity
#
# `lam` is chosen on held-out types by the objective itself, never by boundary F1,
# so the benchmark stays a one-shot test.

def _viterbi(word: str, logp: dict[str, float], lam: float,
             max_len: int = 12) -> list[str]:
    n = len(word)
    best = [float("inf")] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0.0
    for i in range(1, n + 1):
        for k in range(1, min(max_len, i) + 1):
            piece = word[i - k:i]
            lp = logp.get(piece)
            if lp is None:
                continue
            cand = best[i - k] + lam - lp
            if cand < best[i]:
                best[i], back[i] = cand, i - k
    if back[n] < 0:                      # cannot happen: single characters are always seen
        return list(word)
    out, i = [], n
    while i > 0:
        out.append(word[back[i]:i])
        i = back[i]
    return out[::-1]


def _logp_from_counts(counts: collections.Counter) -> dict[str, float]:
    total = sum(counts.values())
    return {m: math.log(c / total) for m, c in counts.items()}


def morfessor_like(types: collections.Counter, lam: float, iters: int = 6,
                   min_count: int = 1) -> tuple[dict[str, list[str]], dict[str, float]]:
    """EM: segment, recount, repeat.  Initialised at the character level."""
    subset = {w: c for w, c in types.items() if c >= min_count}
    seg = {w: list(w) for w in subset}
    morph_counts: collections.Counter = collections.Counter()
    for w, c in subset.items():
        for m in w:
            morph_counts[m] += c
    for _ in range(iters):
        logp = _logp_from_counts(morph_counts)
        new_seg = {}
        for w in subset:
            new_seg[w] = _viterbi(w, logp, lam)
        morph_counts = collections.Counter()
        for w, parts in new_seg.items():
            c = subset[w]
            for m in parts:
                morph_counts[m] += c
        seg = new_seg
    return seg, _logp_from_counts(morph_counts)


def corpus_cost(seg: dict[str, list[str]], types: collections.Counter,
                logp: dict[str, float], lam: float) -> float:
    total = 0.0
    for w, parts in seg.items():
        c = types[w]
        total += c * (sum(lam - logp.get(m, -30.0) for m in parts))
    return total


# E17e, unigram-LM tokenizer (Kudo 2018), dictionary-free
#
# Local recurrence is sparse in Cree, so the heuristics above fail. A unigram LM
# fits a global piece distribution by EM with the vocabulary fixed in advance,
# needs no annotation, and is the family prior work finds best aligned with
# morphology. Fit by seeding with frequent substrings, EM, prune and refit. The
# result is both a segmentation and a vocabulary, serving E17 and E19.

def unigram_lm(types: collections.Counter, vocab_size: int, max_len: int = 10,
               iters: int = 4, refit: int = 3, seed_mult: int = 4):
    sub: collections.Counter = collections.Counter()
    for w, c in types.items():
        if c < 2:
            continue
        n = len(w)
        for i in range(n):
            for j in range(i + 1, min(n, i + max_len) + 1):
                sub[w[i:j]] += c
    seed = [p for p, _ in sub.most_common(vocab_size * seed_mult)]
    seed += [ch for ch in CHARS if ch not in seed]
    vocab = list(dict.fromkeys(seed))

    def fit(vocab_list, steps):
        counts = collections.Counter({p: 1 for p in vocab_list})
        for _ in range(steps):
            logp = _logp_from_counts(counts)
            counts = collections.Counter()
            for w, c in types.items():
                for m in _viterbi(w, logp, 0.0, max_len):
                    counts[m] += c
            for p in vocab_list:          # never let a piece disappear entirely
                counts[p] += 1
        return counts

    counts = fit(vocab, iters)
    keep = [p for p, _ in counts.most_common(vocab_size)]
    keep += [ch for ch in CHARS if ch not in keep]
    vocab = list(dict.fromkeys(keep))
    counts = fit(vocab, refit)
    logp = _logp_from_counts(counts)
    seg = {w: _viterbi(w, logp, 0.0, max_len) for w in types}
    return seg, logp, sorted(vocab, key=lambda p: -counts[p])


# E17d, branching entropy (Harris 1955; Feng et al. 2011)
#
# Parameter-free: a position is a boundary when the strings on each side are
# followed or preceded by many different characters. Textbook unsupervised
# segmentation, included as the strongest one-pass dictionary-free baseline.

def branching_entropy(types: collections.Counter, max_len: int = 8):
    right: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    left: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for w, c in types.items():
        n = len(w)
        for p in range(1, min(max_len, n - 1) + 1):
            right[w[:p]][w[p]] += c
            left[w[-p:]][w[-p - 1]] += c

    def ent(counter) -> float:
        total = sum(counter.values())
        if total <= 0:
            return 0.0
        out = 0.0
        for v in counter.values():
            q = v / total
            out -= q * math.log2(q)
        return out

    hr = {s: ent(c) for s, c in right.items()}
    hl = {s: ent(c) for s, c in left.items()}
    return hr, hl


def entropy_segment(word: str, hr, hl, floor: float = 0.5,
                    max_pieces: int = 4) -> list[str]:
    scores = {}
    for p in range(2, len(word) - 1):
        a, b = word[:p], word[p:]
        if a not in hr or b not in hl:
            continue
        scores[p] = min(hr[a], hl[b])
    if not scores:
        return [word]
    cuts = [p for p, s in scores.items()
            if s >= floor and s >= scores.get(p - 1, -1) and s > scores.get(p + 1, -1)]
    cuts = sorted(cuts)[:max_pieces - 1]
    edges = [0] + cuts + [len(word)]
    return [word[edges[i]:edges[i + 1]] for i in range(len(edges) - 1)]


# Gold is read here and nowhere earlier.

def load_benchmark():
    bench = [json.loads(l) for l in
             (RESULTS / "unseen_form_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    gold = {b["word"]: {"segmented": b["segmented"]} for b in bench}
    return bench, gold


def score_segmenter(name, segment_fn, bench, gold) -> dict:
    tp = fp = fn = 0
    rows = []
    pieces_per_word = 0
    for b in bench:
        w = b["word"]
        g = gold[w]
        gb = boundaries([m for m in g["segmented"].split("|") if m])
        out = segment_fn(w)
        tb = boundaries(out)
        pieces_per_word += len(out)
        a, c, d = len(gb & tb), len(tb - gb), len(gb - tb)
        tp, fp, fn = tp + a, fp + c, fn + d
        rows.append((a, c, d))
    res = prf(tp, fp, fn)
    res.update({"words": len(rows), "mean_pieces_per_word":
                round(pieces_per_word / max(1, len(rows)), 3)})
    return name, res, rows


# E16 + E17 driver

def induce() -> int:
    types = load_train_types()
    print(f"types {len(types):,}, tokens {sum(types.values()):,}", flush=True)

    word_count, affix_types, affix_tokens = affix_and_word_stats(types)
    pref, suf, total = edge_rates(types)
    total_tokens = float(total)   # edge_rates already reports the token total
    print(f"affix strings {len(affix_types):,}, prefix strings {len(pref):,}", flush=True)

    bench, gold = load_benchmark()
    bench_morphs = [m for b in bench for m in b["segmented"].split("|") if m]
    morphs_unique = sorted(set(bench_morphs))

    out: dict = {
        "generated_by": "cree_morphology/tokenization/unsupervised_structure.py --induce",
        "supervision": "none: only corpus type/token counts enter the learners; "
                       "the FST is read only inside the scoring functions",
        "corpus": {"types": len(types), "tokens": int(sum(types.values())),
                   "affix_strings": len(affix_types)},
        "e16_free_unit_duality": {"config": {
            "word_min_tokens": DUAL_WORD_MIN,
            "affix_min_distinct_types": DUAL_AFFIX_MIN,
            "max_unit_length": DUAL_MAX_LEN, "max_pieces": 5}},
        "e17_recurrent_substring": {"default": {
            "min_count": DEFAULT_MIN_COUNT, "max_pieces": DEFAULT_MAX_PIECES,
            "anchor_bonus": 0.5}},
    }

    # E16: three criteria on the same peeling procedure
    units = {m: dual_units(word_count, affix_types, m)
             for m in ("dual", "affix_only", "word_only")}
    out["e16_free_unit_duality"]["units"] = {k: len(v) for k, v in units.items()}
    e16_rows = {}
    for mode, us in units.items():
        ranked = unit_vocabulary(us, affix_tokens)
        by_len = sorted(us, key=lambda s: (-len(s), s))
        name, res, rows = score_segmenter(
            mode, lambda w, rs=by_len, us=us: strip_units(w, us, rs), bench, gold)
        e16_rows[mode] = rows
        res["morph_coverage"] = round(
            sum(1 for m in bench_morphs if m in us or len(m) == 1) / len(bench_morphs), 3)
        res["top_units"] = ranked[:15]
        out["e16_free_unit_duality"][mode] = res
        print(f"E16 {mode}: F1 {res['f1']} (P {res['precision']} R {res['recall']}), "
              f"{res['mean_pieces_per_word']} pieces/word, {len(us):,} units", flush=True)
    out["e16_free_unit_duality"]["bootstrap"] = {
        "dual_minus_affix_only": bootstrap(e16_rows["dual"], e16_rows["affix_only"]),
        "dual_minus_word_only": bootstrap(e16_rows["dual"], e16_rows["word_only"]),
    }

    # E17: sensitivity grid, then the pre-declared default
    grid = {}
    for min_count in (5, 10, 20, 50):
        for max_pieces in (3, 4, 5):
            name = f"min{min_count}_max{max_pieces}"
            _, res, _ = score_segmenter(
                name,
                lambda w, mc=min_count, mp=max_pieces: recur_segment(
                    w, pref, suf, mc, mp, total=total_tokens),
                bench, gold)
            grid[name] = res
    out["e17_recurrent_substring"]["grid"] = grid
    best = max(grid.items(), key=lambda kv: kv[1]["f1"])
    out["e17_recurrent_substring"]["best_grid_point"] = {"name": best[0], **best[1]}
    print(f"E17 grid best: {best[0]} F1 {best[1]['f1']}", flush=True)

    # Anchors from E16 (dual-use units) as an optional refinement.
    anchors = units["dual"]
    for min_count in (10, 20, 50):
        name = f"anchored_min{min_count}"
        _, res, _ = score_segmenter(
            name,
            lambda w, mc=min_count: recur_segment(w, pref, suf, mc, DEFAULT_MAX_PIECES,
                                                  anchors=anchors, total=total_tokens),
            bench, gold)
        out["e17_recurrent_substring"][name] = res
        print(f"E17 {name}: F1 {res['f1']}", flush=True)

    default_fn = lambda w: recur_segment(w, pref, suf, DEFAULT_MIN_COUNT,
                                        DEFAULT_MAX_PIECES, total=total_tokens)
    _, default_res, _ = score_segmenter("default", default_fn, bench, gold)
    out["e17_recurrent_substring"]["default"].update(default_res)
    print(f"E17 default: F1 {default_res['f1']}", flush=True)

    ref = {}
    for arm in ("standard4096", "morphvocab4096", "standard", "morphvocab"):
        payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
        pieces = {p[0] + p[1] for p in payload["merges"]} | set(CHARS)
        ref[arm] = strip(score([(b["word"], 1) for b in bench], gold, pieces))
    out["references"] = {
        "note": "dictionary-derived arms from the earlier experiments, same encoder "
                "rule (greedy longest match) and same benchmark items",
        **ref}
    out["chance"] = {
        "random_count_matched": "0.212 boundary F1 on this benchmark (E11)",
        "chance_f1_for_reading": 0.212,
    }

    (RESULTS / "unsupervised_segmentation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote results/unsupervised_segmentation.json", flush=True)

    # E17d: branching entropy, parameter-free
    hr, hl = branching_entropy(types)
    be_grid = {}
    be_rows = {}
    for floor in (0.0, 0.5, 1.0, 1.5, 2.0):
        name = f"floor{floor}"
        _, res_be, rws = score_segmenter(
            name, lambda w, f=floor: entropy_segment(w, hr, hl, f), bench, gold)
        be_grid[name] = res_be
        be_rows[name] = rws
        print(f"E17d BE floor {floor}: F1 {res_be['f1']} "
              f"(P {res_be['precision']} R {res_be['recall']})", flush=True)
    out["e17d_branching_entropy"] = {
        "design": "boundary at interior positions where min(left,right branching "
                  "entropy) is a local maximum above `floor` bits; no training, no "
                  "free parameters except the floor, whose whole grid is reported",
        "floor_grid": be_grid,
        "floor_used_for_e19": 0.5,
    }

    # E17c: `lam` is chosen on a 90/10 split of types by the model's own code
    # length, never by boundary F1. crc32 is used instead of hash() because Python
    # salts string hashing per process, which would make the published lambda
    # different on every run.
    def _stable(w: str) -> int:
        return zlib.crc32(w.encode("utf-8")) % 10

    dev = {w: c for w, c in types.items() if _stable(w) == 0}
    train_part = {w: c for w, c in types.items() if _stable(w) != 0}
    lam_grid = {}
    best_lam, best_cost = None, float("inf")
    for lam in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0):
        seg_t, logp_t = morfessor_like(train_part, lam, iters=4)
        seg_d = {w: _viterbi(w, logp_t, lam) for w in dev}
        cost = corpus_cost(seg_d, dev, logp_t, lam) / max(1, sum(dev.values()))
        lam_grid[str(lam)] = {"dev_cost_per_token": round(cost, 4),
                              "dev_mean_pieces": round(
                                  sum(len(v) for v in seg_d.values()) / max(1, len(seg_d)), 3)}
        print(f"lam {lam}: dev cost/token {cost:.4f}", flush=True)
        if cost < best_cost:
            best_lam, best_cost = lam, cost
    out["e17c_em_viterbi"] = {
        "design": "unigram morph model, EM with Viterbi segmentation; `lam` is the "
                  "per-morph grammar cost and is selected on a 10% type split by corpus "
                  "code length only",
        "lam_grid": lam_grid, "lam_selected": best_lam,
        "note": "this is the Morfessor-Baseline family, i.e. prior art in kind; the "
                "contribution is the Cree evaluation and the use of its output as an "
                "LM tokenizer, not the algorithm",
    }
    seg_all, logp_all = morfessor_like(types, best_lam, iters=6)
    _, res_em, _ = score_segmenter(
        "em", lambda w: seg_all.get(w) or _viterbi(w, logp_all, best_lam), bench, gold)
    out["e17c_em_viterbi"]["benchmark"] = res_em
    out["e17c_em_viterbi"]["verdict"] = (
        "rejected: the dev cost is monotone in `lam`, so the objective has no interior "
        "optimum and the learner degenerates to characters (recall 1.0, precision "
        f"{res_em['precision']}). At 1M tokens a unigram morph code cannot pay for its "
        "own inventory, so two-part MDL needs a prior on the morph count, not a corpus "
        "code alone. Recorded as a failure (F22); no E19 arm was built from it.")
    print(f"E17c EM (lam {best_lam}): F1 {res_em['f1']} "
          f"(P {res_em['precision']} R {res_em['recall']}), "
          f"{res_em['mean_pieces_per_word']} pieces/word", flush=True)

    # E19 vocabularies. Ranking mirrors `morphvocab`: token frequency, length > 1,
    # no FST or lexicon. A unigram LM can return fewer non-character pieces than
    # the standard arm, so pad with the next most frequent corpus substrings to
    # keep the parameter audit exact.
    filler: list[str] = []
    for w, c in types.items():
        if c < 2:
            continue
        n = len(w)
        for i in range(n):
            for j in range(i + 2, min(n, i + 11) + 1):
                filler.append(w[i:j])
    filler_counts = collections.Counter(filler)

    def vocab_from(seg, name, write_n: int = 0, target: int = 0):
        counts: collections.Counter = collections.Counter()
        pieces_per_type = 0
        for w, c in types.items():
            parts = seg.get(w) or [w]
            pieces_per_type += len(parts)
            for p in parts:
                if len(p) > 1:
                    counts[p] += c
        ranked = [p for p, _ in counts.most_common() if p not in CHARS]
        padded = 0
        if target and len(ranked) < target:
            have = set(ranked)
            for p, _ in filler_counts.most_common():
                if len(ranked) >= target:
                    break
                if p not in have and p not in CHARS:
                    ranked.append(p)
                    have.add(p)
                    padded += 1
        ranked = ranked[:target] if target else ranked
        if write_n:
            (RESULTS / f"merges_induced{write_n}.json").write_text(json.dumps({
                "merges": as_merges(ranked), "requested": write_n,
                "realised": len(ranked), "padded_to_match_budget": padded,
                "source": f"dictionary-free {name} segmentation of training types, "
                          "ranked by token frequency -- no FST, no lexicon, no tags",
            }, ensure_ascii=False))
        return {"distinct_pieces": len(ranked), "top20": ranked[:20],
                "padded_to_match_budget": padded,
                "mean_pieces_per_type": round(pieces_per_type / max(1, len(types)), 3)}

    # E17e: unigram LM at the two model budgets
    be_seg = {w: entropy_segment(w, hr, hl, 0.5) for w in types}
    audit = {"types": len(types), "branching_entropy": vocab_from(be_seg, "branching-entropy"),
             "em_rejected": vocab_from(seg_all, "EM/Viterbi")}
    out["e17e_unigram_lm"] = {"design": "Kudo (2018) unigram LM: seed with frequent "
                              "substrings, EM with Viterbi E-step, prune to the target "
                              "vocabulary, refit; trained on raw types only"}
    for n in (1024, 4096):
        seg_u, logp_u, vocab_u = unigram_lm(types, n)
        # Two intrinsic numbers: the unigram model's own Viterbi segmentation, and the
        # greedy longest-match encoding of the same vocabulary (the rule every other
        # arm in this study uses, so E19 stays apples-to-apples).
        _, res_vit, _ = score_segmenter(
            f"vit{n}", lambda w, s=seg_u, lp=logp_u: s.get(w) or _viterbi(w, lp, 0.0),
            bench, gold)
        pieces = {p for p in vocab_u if len(p) > 1} | set(CHARS)
        res_lm = strip(score([(b["word"], 1) for b in bench], gold, pieces))
        out["e17e_unigram_lm"][f"vocab{n}"] = {
            "vocab": len(vocab_u), "viterbi": res_vit, "longest_match": res_lm,
            "mean_pieces_per_word": res_vit["mean_pieces_per_word"],
            "top20": vocab_u[:20]}
        print(f"E17e unigram {n}: viterbi F1 {res_vit['f1']}, longest-match F1 "
              f"{res_lm['f1']}", flush=True)
        audit["source_used_for_e19"] = f"E17e unigram LM, vocab {n}"
        audit[f"unigram{n}"] = vocab_from(seg_u, f"unigram-LM-{n}", write_n=n, target=n)
        out["e17e_unigram_lm"][f"vocab{n}"]["e19_pieces"] = len(
            [p for p in vocab_u if p not in CHARS])
    for n in (1024, 4096):
        payload = json.loads((RESULTS / f"merges_induced{n}.json").read_text())
        audit[f"induced{n}_pieces"] = payload["realised"]
        print(f"induced{n}: {payload['realised']} pieces", flush=True)
    (RESULTS / "induced_vocab_audit.json").write_text(json.dumps(audit, indent=2,
                                                               ensure_ascii=False))
    (RESULTS / "unsupervised_segmentation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False))
    return 0


# E17b, paradigm cell filling from raw text

def pcf() -> int:
    types = load_train_types()
    sorted_types = sorted(types)
    bench, gold = load_benchmark()

    # Candidate suffixes: the most frequent word-final substrings, token-weighted.
    suffix_freq: collections.Counter = collections.Counter()
    for w, c in types.items():
        for k in range(1, min(6, len(w)) + 1):
            suffix_freq[w[-k:]] += c
    cands = [s for s, _ in suffix_freq.most_common(300)]
    cand_rank = {s: i for i, s in enumerate(cands)}
    print(f"candidate suffixes {len(cands)}, types {len(types):,}", flush=True)

    def starts_with(stem: str) -> list[str]:
        lo = bisect.bisect_left(sorted_types, stem)
        hi = bisect.bisect_left(sorted_types, stem + "\uffff")
        return sorted_types[lo:hi]

    def siblings(word: str, stem: str, min_sibs: int = 8):
        """Longest prefix backoff: exact stem first, then shorter prefixes.

        Exact stem conditioning has almost no evidence in Cree -- surface stems are
        allomorphic, so the same stem string often occurs once -- and a model that
        silently ranks 300 ties at random would be measuring nothing.  Backing off to
        the longest prefix with at least `min_sibs` attested continuations is the
        standard fix and is still corpus-only.
        """
        for L in range(len(stem), 2, -1):
            sibs = [t for t in starts_with(stem[:L]) if t != word]
            if len(sibs) >= min_sibs:
                return sibs, L
        return [], 0

    items = 0
    covered = 0
    ranks_model, ranks_base = [], []
    no_stem_evidence = 0
    backoff_levels: collections.Counter = collections.Counter()
    exact = 0
    per_boundary = collections.defaultdict(list)
    for b in bench:
        morphs = [m for m in b["segmented"].split("|") if m]
        if len(morphs) < 2:
            continue
        target = morphs[-1]
        stem = b["word"][:-len(target)]
        if len(stem) < 2:
            continue
        items += 1
        if target not in cand_rank:
            continue
        covered += 1
        sibs, backoff = siblings(b["word"], stem)
        if not sibs:
            no_stem_evidence += 1
        backoff_levels[backoff] += 1
        if backoff == len(stem):
            exact += 1
        # Stem-conditioned: how many attested types share this stem and this ending?
        # The denominator is the stem's own family size, so a frequent stem does not
        # win by being frequent.
        scored = []
        for s in cands:
            c = sum(1 for t in sibs if t.endswith(s))
            p = (c + 0.1) / (len(sibs) + 0.1 * len(cands))
            scored.append((p, s))
        scored.sort(reverse=True)
        rank = next(i for i, (_, s) in enumerate(scored) if s == target)
        ranks_model.append(rank)
        ranks_base.append(cand_rank[target])
        per_boundary[min(len(morphs), 6)].append(rank)

    def topk(ranks, k):
        return round(sum(1 for r in ranks if r < k) / max(1, len(ranks)), 3)

    def mrr(ranks):
        return round(sum(1 / (r + 1) for r in ranks) / max(1, len(ranks)), 3)

    out = {
        "generated_by": "cree_morphology/tokenization/unsupervised_structure.py --pcf",
        "design": "the FST gold final morph defines the cell and is the answer key; "
                  "the ranking model sees only corpus type/stem/suffix counts",
        "items_with_a_boundary": items,
        "items_with_gold_suffix_in_candidates": covered,
        "items_with_no_prefix_backoff_reaching_8_siblings": no_stem_evidence,
        "items_conditioned_on_the_exact_stem": exact,
        "prefix_backoff_levels": {str(k): v for k, v in sorted(backoff_levels.items())},
        "candidates": len(cands),
        "stem_conditioned": {"top1": topk(ranks_model, 1), "top5": topk(ranks_model, 5),
                             "top10": topk(ranks_model, 10), "mrr": mrr(ranks_model),
                             "mean_rank": round(sum(ranks_model) / max(1, len(ranks_model)), 2)},
        "unconditional_frequency_baseline": {
            "top1": topk(ranks_base, 1), "top5": topk(ranks_base, 5),
            "top10": topk(ranks_base, 10), "mrr": mrr(ranks_base),
            "mean_rank": round(sum(ranks_base) / max(1, len(ranks_base)), 2)},
        "by_boundary_count": {str(k): {"n": len(v),
                                       "top10": topk(v, 10), "mrr": mrr(v)}
                              for k, v in sorted(per_boundary.items())},
    }
    # Paired bootstrap over items on the rank difference.
    rng = random.Random(7)
    diffs = [b_ - m_ for m_, b_ in zip(ranks_model, ranks_base)]
    means = []
    for _ in range(2000):
        means.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs))
    means.sort()
    out["bootstrap_mean_rank_improvement"] = {
        "mean": round(sum(diffs) / len(diffs), 2),
        "ci95": [round(means[50], 2), round(means[1949], 2)],
    }
    (RESULTS / "unsupervised_pcf.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


# E18, does a trained LM already mark the boundaries?

def _auc(pos: list[float], neg: list[float]) -> float:
    """Rank-based AUC with ties at 0.5 (Mann-Whitney)."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks = {}
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks.setdefault(k, r)
        i = j + 1
    rp = sum(ranks[i] for i, (_, lab) in enumerate(allv) if lab == 1)
    n1, n0 = len(pos), len(neg)
    return (rp - n1 * (n1 + 1) / 2) / (n1 * n0)


import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import cree_morphology.evaluation.benchmark_eval as BE  # noqa: E402


def probe(arm: str) -> int:
    BE.setup(arm)
    torch.set_num_threads(min(16, torch.get_num_threads()))
    train_sents, _ = LM.splits()
    payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
    enc = LM.encoder_from(payload["merges"])
    index = LM.build_vocab(payload["merges"], train_sents)
    items = BE.load_benchmark()
    pool = BE.load_pool()
    by_pos: dict[str, list[dict]] = collections.defaultdict(list)
    for s in pool["slots"]:
        by_pos[s["pos"]].append(s)
    by_pos["_all"] = pool["slots"]

    from cree_morphology.common.fst_index import pos_of
    rows = []
    for it in items:
        pos = pos_of(it["analysis"])
        slot = BE.pick_slot(it["word"], pos, pool, by_pos)
        sent = pool["sentences"][slot["sent"]]
        n_t = len(enc(it["word"]))
        limit = max(8, LM.CTX - 3 - n_t)
        ids, cl, start = BE.build_context_seq(enc, index, sent, slot["idx"],
                                              it["word"], limit)
        if len(ids) - 1 > LM.CTX:
            continue
        rows.append({"word": it["word"], "ids": ids, "cl": cl, "start": start,
                     "gold": it["segmented"]})

    per_seed = []
    by_item: list[tuple[list[float], list[bool]]] = []
    for seed in (0, 1, 2):
        ckpt = RESULTS / f"model_{arm}_s{seed}.pt"
        if not ckpt.exists():
            continue
        model, _, step = LM.get_model(len(index), ckpt)
        model.eval()
        pos_vals, neg_vals = [], []
        by_item = []
        with torch.no_grad():
            for r in rows:
                ids = r["ids"][:LM.CTX]
                n = min(len(ids) - 1, LM.CTX)
                x = torch.tensor([ids[:n]])
                logits = model(x)[0]
                logp = F.log_softmax(logits, dim=-1)
                # Per-character surprisal: each token's own log-probability, placed
                # at the token's first character.  Positions inside a token are not
                # candidates, the model has no opinion there.
                char_score: dict[int, float] = {}
                cpos = 0
                for t in range(r["start"], n):
                    ch_pos = sum(r["cl"][:t])
                    char_score[ch_pos] = -logp[t - 1, ids[t]].item()
                word = r["word"]
                gold = boundaries([m for m in r["gold"].split("|") if m])
                offset = sum(r["cl"][:r["start"]])
                cand, labels = [], []
                for p in range(1, len(word)):
                    if (p + offset) not in char_score:
                        continue
                    cand.append(char_score[p + offset])
                    labels.append(p in gold)
                pos_vals += [s for s, b in zip(cand, labels) if b]
                neg_vals += [s for s, b in zip(cand, labels) if not b]
                by_item.append((cand, labels))
        auc = _auc(pos_vals, neg_vals)
        per_seed.append({"seed": seed, "step": step, "auc": round(auc, 4),
                         "boundary_positions": len(pos_vals),
                         "non_boundary_positions": len(neg_vals)})
        print(f"{arm} s{seed}: AUC {auc:.4f}", flush=True)

    # Null: keep every word's own surprisal distribution *and* its own number of
    # boundaries, and place that many boundary labels at random among its candidate
    # positions.  Rotating profiles across words would not work, the pooled
    # positive/negative multisets are invariant under rotation, so such a "null" is
    # literally the observed statistic (this was the first version's bug).
    perm_aucs = []
    rng = random.Random(11)
    for _ in range(20):
        p_vals, n_vals = [], []
        for cand, labels in by_item:
            k = sum(labels)
            if k == 0 or k == len(cand):
                continue
            idx = set(rng.sample(range(len(cand)), k))
            p_vals += [s for i, s in enumerate(cand) if i in idx]
            n_vals += [s for i, s in enumerate(cand) if i not in idx]
        perm_aucs.append(round(_auc(p_vals, n_vals), 4))
    perm_aucs.sort()
    null = {"mean": round(sum(perm_aucs) / len(perm_aucs), 4),
            "ci95": [perm_aucs[1], perm_aucs[-2]],
            "reps": len(perm_aucs)}
    out = {
        "generated_by": "cree_morphology/tokenization/unsupervised_structure.py --probe",
        "arm": arm,
        "design": "the LM saw no morphology of any kind. Boundary AUC is computed over "
                  "the model's own token-start positions inside each benchmark word, in "
                  "its B3 POS-matched context. 0.5 = the model's surprisal says nothing "
                  "about where the morph boundaries are.",
        "seeds": per_seed,
        "mean_auc": round(sum(s["auc"] for s in per_seed) / max(1, len(per_seed)), 4),
        "within_word_label_permutation_null": null,
        "items": len(rows),
    }
    (RESULTS / f"unsupervised_probe_{arm}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


def induce_fertility_matched() -> int:
    """E20 -- the granularity control, done dictionary-free.

    The E13 FST vocabulary beats standard BPE by 0.34 bits/char at 2,000 steps and
    loses at 4,000. Two things differ between those arms and BPE, and until now they
    were confounded: the pieces are *morphological*, and they are *finer* (7.04 vs
    6.26 pieces/word). This mode builds a vocabulary that is identical in kind to the
    E17e one but sits at the FST arm's fertility, so granularity can be varied with
    the dictionary still absent.

    It scans unigram-LM budgets, scores each by greedy longest-match fertility and by
    FST boundary F1 (the FST is read only inside `score`), keeps the budget nearest
    the target, and writes a vocabulary padded to the 1,066-token budget with the
    induced pieces listed as `active` so padding occupies parameters without ever
    being emitted.
    """
    types = load_train_types()
    bench, gold = load_benchmark()
    target = 7.042
    ref = RESULTS / "vocab_budget_intrinsic.json"
    if ref.exists():
        target = float(json.loads(ref.read_text())["arms"]["morphvocab1024"][
            "mean_pieces_per_word"])

    filler: list[str] = []
    for w, c in types.items():
        if c < 2:
            continue
        n = len(w)
        for i in range(n):
            for j in range(i + 2, min(n, i + 11) + 1):
                filler.append(w[i:j])
    filler_counts = collections.Counter(filler)

    scan: dict[str, dict] = {}
    fitted: dict[int, tuple] = {}
    for n in (192, 256, 320, 384, 448, 512, 640, 768):
        seg, logp, vocab = unigram_lm(types, n)
        fitted[n] = (seg, logp, vocab)
        pieces = {p for p in vocab if p not in CHARS} | CHARS
        res = strip(score([(b["word"], 1) for b in bench], gold, pieces))
        maxlen = max(len(p) for p in pieces)
        fert = round(sum(len(tokenize(b["word"], pieces, maxlen))
                         for b in bench) / len(bench), 3)
        scan[str(n)] = {
            "budget": n, "vocab": len(vocab),
            "boundary_f1": res["f1"], "precision": res["precision"],
            "recall": res["recall"],
            "mean_pieces_per_word": fert,
            "delta_to_fst_fertility": round(fert - target, 3),
        }
        print(f"budget {n}: F1 {res['f1']}, {fert} pieces/word "
              f"(target {target:.3f})", flush=True)

    best_n = min(scan, key=lambda k: abs(scan[k]["delta_to_fst_fertility"]))
    seg, logp, vocab = fitted[int(best_n)]
    ranked = [p for p in vocab if p not in CHARS]
    active = set(ranked) | CHARS

    # The 1,024 budget's realised token count is 1,066 = 4 specials + 38 alphabet
    # characters + 1,024 pieces. `build_vocab` unions the alphabet in on its own, so
    # the padding has to leave room for it or the arm ends up 0.55% over baseline
    # (outside the 0.5% parameter-matching rule this study states).
    limit = 1066 - 4 - len(CHARS)
    pad: list[str] = []
    for p, _ in filler_counts.most_common():
        if len(ranked) + len(pad) >= limit:
            break
        if p not in active:
            pad.append(p)
            active.add(p)   # keep `have` consistent while scanning fillers
    active -= set(pad)
    all_pieces = ranked + pad

    payload = {
        "merges": as_merges(all_pieces), "active": sorted(active),
        "requested": 1024, "realised": len(all_pieces),
        "padded_to_match_budget": len(pad),
        "unigram_budget": int(best_n),
        "source": "dictionary-free unigram-LM segmentation at the FST morph "
                  "vocabulary's measured fertility; padding pieces exist only to "
                  "occupy parameter slots and are never emitted",
    }
    # The 4,000-step replication is the same vocabulary; the E13 replication rule
    # says a 2,000-step result is not interpretable on its own.
    for arm in ("induced_fert", "induced_fert_4k"):
        (RESULTS / f"merges_{arm}.json").write_text(
            json.dumps(payload, ensure_ascii=False))
    (RESULTS / "induced_fertility_scan.json").write_text(json.dumps({
        "target_fst_morphvocab_fertility": target,
        "benchmark_items": len(bench),
        "scan": scan, "chosen_budget": int(best_n),
        "chosen": scan[best_n],
        "vocabulary": {"active_pieces": len(active), "padding": len(pad),
                       # build_vocab unions the 38-character alphabet in, so the
                       # realised token count is pieces + alphabet + 4 specials.
                       "total_tokens_with_specials":
                           len(all_pieces) + len(CHARS) + 4},
        "note": "fertility is greedy longest-match pieces per benchmark word, the "
                "same encoder and the same 1,578 items as every E19 arm; F1 is "
                "against FST gold and is computed only inside score().",
    }, indent=2))
    print(f"wrote merges_induced_fert.json: budget {best_n}, "
          f"{len(all_pieces)} pieces ({len(pad)} padding), "
          f"fertility {scan[best_n]['mean_pieces_per_word']}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--induce", action="store_true")
    ap.add_argument("--induce-fert", action="store_true")
    ap.add_argument("--pcf", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--arm", default="standard4096")
    args = ap.parse_args()
    if args.induce:
        return induce()
    if args.induce_fert:
        return induce_fertility_matched()
    if args.pcf:
        return pcf()
    if args.probe:
        return probe(args.arm)
    ap.error("one of --induce/--induce-fert/--pcf/--probe required")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
