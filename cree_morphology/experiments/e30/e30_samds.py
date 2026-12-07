"""E30: slot-aware analogical MDL segmentation (SAMDS).

Unsupervised, dictionary-free, key-free.  Four components, each switchable so
the two primary ablations are exact re-runs of the same code:

1. **Slot template** - a word is ``prefix* stem+ suffix*``; each zone has its own
   lexicon and its own length prior.  Costs stored in the payload are *nats*
   (positive = expensive), not log-probabilities.
2. **MDL objective** - corpus cost (negative log slot-conditional probability)
   plus a vocabulary description length of ``(len+1)·log(A)`` nats per type,
   charged per occurrence.
3. **Analogical proposals** - a candidate stem/affix boundary is rewarded when
   the stem it creates is *productive*: it has been seen with several distinct
   endings elsewhere in the corpus.  The reward reweights the DP; it never
   forces a cut.
4. **Reuse consistency** - after the MDL rounds, a small piece LM is trained on
   the induced segmentation and each piece's mean surprisal is added back as a
   cost.  **One round only** (an EM-style approximation, stated as such in the
   prereg); joint optimisation is future work.

Fitting text is ``data/lm_train.jsonl``, the same text the E29 BPE/Morfessor/
unigram payloads were fitted on, so the comparison is like for like.  The human
key and the held-out splits are never read here.

    python cree_morphology/experiments/e30/e30_samds.py --fit --out results/e30_tokenizers/samds.json
    python cree_morphology/experiments/e30/e30_samds.py --fit --ablate proposal --out .../samds_no_prop.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e28.e28_tok import load_payload, viterbi  # noqa: E402

DATA = ROOT / "data"
OUTDIR = ROOT / "results" / "e30_tokenizers"

MAXLEN = 10            # longest piece, same cap as the E28 tokenizers
BUDGET = 1024          # non-special pieces, same as every other E30 system
ALPHA = 0.1            # add-alpha smoothing inside a slot
MDL_W = 1.0            # weight on the vocabulary description length
GAMMA = 0.5            # analogical-proposal weight
MU = 0.05              # reuse-consistency weight
ROUNDS = 3             # EM rounds before the reuse round
MIN_STEM = 2           # a stem is at least two characters
PRODUCTIVE = 5         # distinct endings that make a stem "productive"
CLEAN_CHARS = set("abcdefghijklmnopqrstuvwxyzâêîôûāēīōū'-")


# Corpus
def _clean(raw: str) -> str:
    return "".join(ch for ch in raw.lower() if ch in CLEAN_CHARS)


def read_types(path: Path) -> collections.Counter:
    """Word types and counts from a sentence file, E28's cleaning rules."""
    c: collections.Counter = collections.Counter()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            words = [_clean(w) for w in json.loads(line)["text"].split()]
            c.update(w for w in words if len(w) > 1)
    return c


# Costs
def slot_logp(counts: dict[str, int]) -> dict[str, float]:
    total = sum(counts.values()) + ALPHA * max(1, len(counts))
    return {p: math.log((c + ALPHA) / total) for p, c in counts.items()}


def mdl_penalty(piece: str, count: float, alphabet: int,
                mdl_w: float = MDL_W) -> float:
    """Vocabulary description length, in nats, charged per occurrence."""
    if count <= 0:
        return 1e6            # A zero-count piece is effectively unusable.
    return mdl_w * (len(piece) + 1) * math.log(max(alphabet, 2)) / count


def piece_costs(counts: dict[str, float], alphabet: int,
                mdl_w: float = MDL_W) -> dict[str, float]:
    lp = slot_logp(counts)  # type: ignore[arg-type]
    return {p: -lp[p] + mdl_penalty(p, counts[p], alphabet, mdl_w) for p in counts}


# Analogical proposals
def stem_endings(types: collections.Counter, max_affix: int = 6,
                 min_stem: int = MIN_STEM) -> dict[str, set[str]]:
    """stem -> the distinct endings seen on it, over a small affix window.

    For every type and every split ``stem|ending`` with ``|ending| <= max_affix``
    and ``|stem| >= min_stem``, record the ending.  Only observed types are
    counted, so this is raw-text statistics, not a lexicon.
    """
    out: dict[str, set[str]] = collections.defaultdict(set)
    for w in types:
        n = len(w)
        for k in range(1, min(max_affix, n - min_stem) + 1):
            out[w[:n - k]].add(w[n - k:])
    return out


def proposal_bonus(endings: dict[str, set[str]],
                   threshold: int = PRODUCTIVE) -> dict[str, float]:
    """stem -> bonus in [0, 1]; zero for stems with fewer than two endings."""
    scale = math.log1p(threshold * 4)
    return {stem: min(1.0, math.log1p(len(e)) / scale)
            for stem, e in endings.items() if len(e) >= 2}


# DP over the slot template
def segment(
    word: str,
    prefix: dict[str, float],
    stem: dict[str, float],
    suffix: dict[str, float],
    *,
    proposals: dict[str, float] | None = None,
    reuse: dict[str, float] | None = None,
    gamma: float = GAMMA,
    mu: float = MU,
    maxlen: int = MAXLEN,
) -> list[str]:
    """Best ``prefix* stem+ suffix*`` split under the supplied costs.

    State is ``(position, zone, stem_start)``, so the full stem span is known
    when a candidate boundary is scored for productivity.  A word that cannot be
    covered returns its characters (never an invalid partial split).
    """
    n = len(word)
    if n == 0:
        return []
    best: dict[tuple[int, int, int], tuple[float, tuple | None, str]] = {
        (0, 0, 0): (0.0, None, "")}
    for i in range(n):
        here = [(k, v) for k, v in best.items() if k[0] == i]
        for (pos, zone, start), (cost, _back, _piece) in here:
            for k in range(1, min(maxlen, n - pos) + 1):
                p = word[pos:pos + k]
                end = pos + k
                extra = _reuse(reuse, p, mu)
                if zone == 0:
                    c = prefix.get(p)
                    if c is not None:
                        _relax(best, (end, 0, 0), cost + c + extra,
                               (pos, 0, 0), p)
                if zone <= 1:
                    c = stem.get(p)
                    if c is not None:
                        nstart = start if zone == 1 else pos
                        _relax(best, (end, 1, nstart), cost + c + extra,
                               (pos, zone, start), p)
                if zone >= 1:
                    c = suffix.get(p)
                    if c is not None:
                        bonus = (gamma * proposals.get(word[start:pos], 0.0)
                                 if proposals is not None else 0.0)
                        _relax(best, (end, 2, start),
                               cost + c + extra - bonus, (pos, zone, start), p)
    finals = [(k, v) for k, v in best.items() if k[0] == n and k[1] in (1, 2)]
    if not finals:
        return list(word)
    key = min(finals, key=lambda kv: kv[1][0])[0]
    out: list[str] = []
    cur: tuple[int, int, int] | None = key
    while cur is not None:
        _cost, back, piece = best[cur]
        if piece:
            out.append(piece)
        cur = back
    return out[::-1]


def _reuse(reuse: dict[str, float] | None, piece: str, mu: float) -> float:
    if reuse is None or mu == 0.0:
        return 0.0
    return mu * reuse.get(piece, 0.0)


def _relax(best, key, cost, back, piece) -> None:
    old = best.get(key)
    if old is None or cost < old[0] - 1e-12:
        best[key] = (cost, back, piece)


# EM
def fit(
    typed: collections.Counter,
    *,
    ablate: str = "none",
    rounds: int = ROUNDS,
    budget: int = BUDGET,
    reuse_scores: dict[str, float] | None = None,
) -> dict:
    """Fit SAMDS and return a payload.

    ``ablate`` is ``none`` / ``proposal`` (γ = 0) / ``reuse`` (μ = 0) /
    ``slot`` (one lexicon shared by every zone, so the template can no longer
    tell prefix from stem from suffix) / ``mdl`` (``MDL_W = 0``).  The last two
    were added for E31; they leave the ``none`` path byte-identical, which
    ``tests/test_e31.py`` checks against the frozen E30 payload.
    """
    if ablate not in ("none", "proposal", "reuse", "slot", "mdl"):
        raise SystemExit(f"unknown ablation {ablate}")
    if budget is not None and budget < 4:
        raise SystemExit("budget must be None or at least 4")
    alphabet = sorted({ch for w in typed for ch in w})
    A = len(alphabet)
    # Initialise from the E28 Morfessor lexicon: unsupervised, same fit text.
    init = load_payload(ROOT / "results" / "e28_tokenizers" / "morfessor.json")
    counts: dict[str, collections.Counter] = {
        "prefix": collections.Counter(), "stem": collections.Counter(),
        "suffix": collections.Counter()}
    for w, c in typed.items():
        parts = viterbi(w, init["logp"], MAXLEN)
        if len(parts) == 1:
            counts["stem"][parts[0]] += c
        else:
            counts["prefix"][parts[0]] += c
            counts["suffix"][parts[-1]] += c
            for p in parts[1:-1]:
                counts["stem"][p] += c
    # Every character is a legal piece in every slot, so any word is coverable.
    for ch in alphabet:
        for z in ("prefix", "stem", "suffix"):
            if counts[z][ch] == 0:
                counts[z][ch] = 1

    endings = stem_endings(typed)
    proposals = None if ablate == "proposal" else proposal_bonus(endings)
    mu = 0.0 if ablate == "reuse" else MU
    mdl_w = 0.0 if ablate == "mdl" else MDL_W

    def _pool_slots(pc_, st_, su_):
        """No-slot ablation: one lexicon, shared by every zone."""
        if ablate != "slot":
            return {"prefix": pc_, "stem": st_, "suffix": su_}
        merged = collections.Counter()
        merged.update(pc_)
        merged.update(st_)
        merged.update(su_)
        return {"prefix": merged, "stem": merged, "suffix": merged}

    counts = _pool_slots(counts["prefix"], counts["stem"], counts["suffix"])

    history = []
    for r in range(rounds):
        pc = piece_costs(counts["prefix"], A, mdl_w)
        sc = piece_costs(counts["stem"], A, mdl_w)
        fc = piece_costs(counts["suffix"], A, mdl_w)
        reusable = reuse_scores if (r == rounds - 1 and reuse_scores) else None
        pre: collections.Counter = collections.Counter()
        st: collections.Counter = collections.Counter()
        su: collections.Counter = collections.Counter()
        n_pieces = n_tokens = n_fallback = 0
        for w, c in typed.items():
            parts = segment(w, pc, sc, fc, proposals=proposals,
                            reuse=reusable, mu=mu)
            if len(parts) == 1:
                st[parts[0]] += c
            else:
                pre[parts[0]] += c
                su[parts[-1]] += c
                for p in parts[1:-1]:
                    st[p] += c
            if len(parts) > 1 and "".join(parts) != w:
                raise AssertionError((w, parts))
            n_fallback += int(len(parts) == len(w) and len(parts) > 1)
            n_pieces += len(parts) * c
            n_tokens += c
        counts = _pool_slots(pre, st, su)
        history.append({"round": r + 1,
                        "types_per_slot": {z: len(counts[z]) for z in counts},
                        "mean_pieces": round(n_pieces / max(1, n_tokens), 4),
                        "char_fallbacks": n_fallback})
        print(f"  round {r + 1}: {history[-1]['types_per_slot']} "
              f"mean pieces {history[-1]['mean_pieces']} "
              f"fallbacks {n_fallback}", flush=True)

    return _finalise(typed, counts, alphabet, budget, ablate, proposals,
                     reuse_scores, history, rounds,
                     padding=list(init["pieces"]))


def _finalise(typed, counts, alphabet, budget, ablate, proposals, reuse,
              history, rounds, padding: list[str] | None = None) -> dict:
    """Pick the frozen vocabulary and assemble the payload."""
    A = len(alphabet)
    total = budget if budget is not None else 1 << 20
    ranked = sorted(((p, counts[z][p], z) for z in counts for p in counts[z]),
                    key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    pieces = list(dict.fromkeys(alphabet))
    seen = set(pieces)
    for p, _c, _z in ranked:
        if len(pieces) >= total:
            break
        if p not in seen and p:
            pieces.append(p)
            seen.add(p)
    # The slot lexicons are a subset of the initial (Morfessor) lexicon, so on a
    # real corpus they can yield fewer than `budget` distinct pieces.  Pad from
    # that lexicon, exactly as the E28 builders pad to the 1,024-unit budget.
    for p in padding or []:
        if len(pieces) >= total:
            break
        if p not in seen and p:
            pieces.append(p)
            seen.add(p)
    if budget is not None and len(pieces) < budget:
        raise SystemExit(f"only {len(pieces)} pieces for budget {budget}")
    pre_p = piece_costs(counts["prefix"], A)
    st_p = piece_costs(counts["stem"], A)
    su_p = piece_costs(counts["suffix"], A)

    def keep(d: dict[str, float]) -> dict[str, float]:
        out = {p: d[p] for p in pieces if p in d}
        for ch in alphabet:                     # Coverage guarantee.
            out.setdefault(ch, -math.log(A) + 1.0)
        return out

    reuse = {} if ablate == "reuse" else dict(reuse or {})
    return {
        "kind": "samds",
        "ablate": ablate,
        "pieces": pieces,
        "prefix": keep(pre_p),
        "stem": keep(st_p),
        "suffix": keep(su_p),
        "proposals": proposals or {},
        "config": {"gamma": 0.0 if ablate == "proposal" else GAMMA,
                   "mu": 0.0 if ablate == "reuse" else MU,
                   "alpha": ALPHA, "mdl_w": 0.0 if ablate == "mdl" else MDL_W,
                   "rounds": rounds,
                   "maxlen": MAXLEN, "budget": budget,
                   "productive_threshold": PRODUCTIVE},
        "reuse_scored": bool(reuse),
        "history": history,
        "types": len(typed),
        "tokens": int(sum(typed.values())),
    }


def reuse_refit(typed: collections.Counter, payload: dict,
                table: dict[str, float]) -> dict:
    """One E-step with the reuse term on, then rebuild the vocabulary.

    This is the round in which the LM's own surprisals enter the segmentation
    objective.  It is a single round by design (stated in the prereg), not a
    joint optimisation.
    """
    alphabet = sorted({ch for w in typed for ch in w})
    cfg = payload["config"]
    proposals = payload.get("proposals")
    pre: collections.Counter = collections.Counter()
    st: collections.Counter = collections.Counter()
    su: collections.Counter = collections.Counter()
    n_pieces = n_tokens = 0
    for w, c in typed.items():
        parts = segment(w, payload["prefix"], payload["stem"], payload["suffix"],
                        proposals=proposals, reuse=table, mu=cfg["mu"])
        if len(parts) == 1:
            st[parts[0]] += c
        else:
            pre[parts[0]] += c
            su[parts[-1]] += c
            for p in parts[1:-1]:
                st[p] += c
        n_pieces += len(parts) * c
        n_tokens += c
    history = list(payload["history"]) + [{
        "round": "reuse",
        "types_per_slot": {z: len(d) for z, d in
                           (("prefix", pre), ("stem", st), ("suffix", su))},
        "mean_pieces": round(n_pieces / max(1, n_tokens), 4)}]
    return _finalise(typed, {"prefix": pre, "stem": st, "suffix": su},
                     alphabet, cfg["budget"], payload["ablate"], proposals,
                     table, history, cfg["rounds"], padding=payload["pieces"])


# Encoding
def encode_word(word: str, payload: dict, maxlen: int = MAXLEN) -> list[str]:
    return segment(word, payload["prefix"], payload["stem"], payload["suffix"],
                   proposals=payload.get("proposals"),
                   reuse=payload.get("reuse"),
                   gamma=payload["config"]["gamma"],
                   mu=payload["config"]["mu"], maxlen=maxlen)


# Reuse round: a small piece LM scores the pieces it will use.
def reuse_table(typed: collections.Counter, payload: dict, seed: int = 0) -> dict:
    """Mean surprisal per piece under a piece LM trained on this segmentation.

    This is the approximate half of the reuse term: the LM is trained once on
    the final MDL segmentation and its per-piece surprisal is read off the
    corpus, then fed back as a segmentation cost.  It is not a joint objective
    and is described as one EM-style round in the prereg.
    """
    import torch
    import cree_morphology.experiments.e29.e29_model as M

    torch.manual_seed(seed)
    specials = ["<s>", "</s>", "<p>", "▁"]
    index = {p: i for i, p in enumerate(specials + list(payload["pieces"]))}
    seqs: list[list[int]] = []
    for w, c in typed.items():
        ids = [index["▁"]] + [index[p] for p in encode_word(w, payload)]
        seqs.extend([ids] * min(c, 3))   # Frequency-capped, training only.
        if len(seqs) >= 40_000:          # A 300-step LM needs no larger a sample.
            break
    width = 96
    model = M.BpeLM(vocab=len(index), ctx=128)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()
    rng = random.Random(seed)
    for _step in range(300):
        batch = [seqs[rng.randrange(len(seqs))] for _ in range(16)]
        x = torch.full((16, width), index["<p>"], dtype=torch.long)
        y = torch.full((16, width), -100, dtype=torch.long)
        for k, s in enumerate(batch):
            s = s[:width]
            x[k, :len(s)] = torch.tensor(s)
            y[k, :len(s) - 1] = torch.tensor(s[1:])
        logits = model(x[:, :-1])["logits"]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, len(index)), y[:, :width - 1].reshape(-1),
            ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    totals: dict[str, list[float]] = collections.defaultdict(list)
    sample = list(typed.items())[:20_000]     # Deterministic bound on scoring cost.
    with torch.no_grad():
        for w, _c in sample:
            ids = [index["▁"]] + [index[p] for p in encode_word(w, payload)]
            if len(ids) < 2:
                continue
            logp = torch.log_softmax(
                model(torch.tensor([ids[:-1]]))["logits"][0], dim=-1)
            for t in range(1, len(ids)):
                totals[payload["pieces"][ids[t] - 4] if ids[t] >= 4 else "<sp>"] \
                    .append(-float(logp[t - 1, ids[t]]))
    return {p: sum(v) / len(v) for p, v in totals.items() if v}


# CLI
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="add the reuse round to an existing --in payload")
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--ablate", default="none",
                    choices=("none", "proposal", "reuse"))
    ap.add_argument("--out", default=str(OUTDIR / "samds.json"))
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not (args.fit or args.reuse):
        ap.error("one of --fit / --reuse is required")
    t0 = time.time()
    typed = read_types(DATA / "lm_train.jsonl")
    print(f"{len(typed)} types, {sum(typed.values())} tokens", flush=True)
    if args.reuse:
        if not args.inp:
            ap.error("--reuse needs --in")
        payload = json.loads(Path(args.inp).read_text(encoding="utf-8"))
        payload["reuse"] = reuse_table(typed, payload, seed=args.seed)
        payload = reuse_refit(typed, payload, payload["reuse"])
    else:
        payload = fit(typed, ablate=args.ablate, rounds=args.rounds)
        # Write the MDL payload *before* the reuse round: the EM work is the
        # expensive part, and a killed reuse step must not lose it.
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=1) + "\n",
                                  encoding="utf-8")
        print(f"MDL payload written to {args.out} in {time.time() - t0:.0f}s",
              flush=True)
        if args.ablate != "reuse":
            payload["reuse"] = reuse_table(typed, payload, seed=args.seed)
            payload = reuse_refit(typed, payload, payload["reuse"])
    attach = json.dumps({k: v for k, v in payload.items()
                         if k not in ("prefix", "stem", "suffix", "reuse",
                                      "proposals")})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(attach, flush=True)
    print(f"wrote {args.out} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
