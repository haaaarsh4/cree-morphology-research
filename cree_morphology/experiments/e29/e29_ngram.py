"""E29: KN-style n-gram baselines over BPE units and over whole words.

    python cree_morphology/experiments/e29/e29_ngram.py --kind units --stream grid --out results/e29_run
    python cree_morphology/experiments/e29/e29_ngram.py --kind words --stream recomb

These are **deterministic** models: one fit, no seed, no epoch.  They are added
systems (the frozen grid left them `PENDING` with no implementation), so they are
reported as single-fit point estimates with an item-level bootstrap, never with a
seed-level t-test.  The writer emits the same endpoint fields as `e29_run.py`, so
`cree_morphology/experiments/e29/e29_report.py` reads them without a special case.

`units` scores every BPE piece of a word (the same 1,028-unit vocabulary the
`bpe` arm uses); `words` scores whole words.  Boundary precision/recall is the
tokenizer's own segmentation, since an n-gram does not segment.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_arch as A  # noqa: E402
import cree_morphology.experiments.e29.e29_model as M  # noqa: E402
import cree_morphology.experiments.e29.e29_run as R  # noqa: E402
import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402

SPECIAL = {R.BOS, R.EOS, R.PAD, R.SPACE}
HIST = A.ORDER - 1


def unit_fit(tok, sents):
    seqs = []
    for words in sents:
        ids, _clen = tok.encode(words)
        seqs.append(ids[:-1])                  # Drop EOS, keep BOS.
    return A.KNLM(order=A.ORDER, vocab=len(tok.vocab)).fit(seqs)


def word_fit(sents, order=None):
    counter = collections.Counter(w for s in sents for w in s)
    vocab = {w: i + 2 for i, (w, _c) in enumerate(counter.most_common())}
    unk = 1
    seqs = [[0] + [vocab.get(w, unk) for w in s] for s in sents]
    lm = A.KNLM(order=order or A.ORDER, vocab=len(vocab) + 2).fit(seqs)
    return lm, vocab, unk


def select_order(kind: str, sents, dev) -> tuple[int, dict]:
    """Choose the n-gram order on the **dev carve-out only**, never on test.

    Order is a hyper-parameter like λ: it is chosen on data the grid stream has
    already excluded, and the choice is written to
    ``results/e29_ngram_order.json`` so every stream uses the same order.
    """
    cache = ROOT / "results" / "e29_ngram_order.json"
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if kind in saved and saved[kind].get("order"):
            return saved[kind]["order"], saved[kind]["dev_bpc"]
    tok = R.PieceTok("bpe") if kind == "units" else None
    seqs = [(tok.encode(s)[0][:-1]) for s in sents] if tok else None
    scores = {}
    for order in range(1, A.ORDER + 2):
        if tok is not None:
            lm = A.KNLM(order=order, vocab=len(tok.vocab)).fit(seqs)
            nll, chars = score_units(tok, lm, dev)
        else:
            lm, vocab, unk = word_fit(sents, order)
            nll, chars = score_words(lm, vocab, unk, dev)
        scores[order] = round(nll / chars, 4)
        print(f"  dev order {order}: {scores[order]}", flush=True)
    best = min(scores, key=lambda k: scores[k])
    payload = {kind: {"order": best, "dev_bpc": scores,
                     "rule": "argmin dev nats/char on the 2,000-sentence carve-out"}}
    old = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    old.update(payload)
    cache.write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8")
    return best, scores


def score_units(tok, lm, sents) -> tuple[float, int]:
    nll = chars = 0.0
    for words in sents:
        ids, clen = tok.encode(words)
        ids, clen = ids[:-1], clen[:-1]
        for t in range(1, len(ids)):
            nll += -lm.logp(tuple(ids[max(0, t - HIST):t]), ids[t])
            chars += clen[t]
    return nll, int(chars)


def score_words(lm, vocab, unk, sents) -> tuple[float, int]:
    nll = chars = 0.0
    for words in sents:
        ids = [0] + [vocab.get(w, unk) for w in words]
        for t in range(1, len(ids)):
            nll += -lm.logp(tuple(ids[max(0, t - HIST):t]), ids[t])
            chars += len(words[t - 1])
    return nll, int(chars)


def item_bpc_units(tok, lm, words) -> dict[str, float | None]:
    out = {}
    for w in words:
        ids, clen = tok.encode_word(w)
        if len(ids) < 2:
            out[w] = None
            continue
        nll = sum(-lm.logp(tuple(ids[max(0, t - HIST):t]), ids[t])
                  for t in range(1, len(ids)))
        chars = sum(clen[1:])
        out[w] = round(nll / chars, 6) if chars else None
    return out


def item_bpc_words(lm, vocab, unk, words) -> dict[str, float | None]:
    return {w: round(-lm.logp((), vocab.get(w, unk)) / len(w), 6) for w in words}


def next_char_probs(tok, lm, seq) -> torch.Tensor:
    """Unit n-gram -> distribution over the next character (first char of a piece)."""
    ids, _clen = tok.encode_word("".join(seq))
    dist = lm.next_dist(tuple(ids[-HIST:]))
    out = torch.zeros(M.V_CHAR)
    for u, p in dist.items():
        if u >= len(tok.vocab):
            continue
        piece = tok.vocab[u]
        if piece in SPECIAL or not piece:
            continue
        out[M.ID.get(piece.lstrip("▁")[0], M.ID[M.UNK])] += p
    if float(out.sum()) > 0:
        out /= float(out.sum())
    return out


def complete(tok, lm, word, max_steps=24) -> str:
    got = list(word[:max(1, len(word) // 2)])
    blocked = [M.ID[b] for b in (M.BOS, M.EOS, M.PAD, M.SPACE, M.UNK)]
    for _ in range(max_steps):
        if len(got) >= len(word):
            break
        probs = next_char_probs(tok, lm, got).clone()
        probs[blocked] = 0.0
        got.append(M.BYTES[int(probs.argmax())])
    return "".join(got)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("units", "words"), required=True)
    ap.add_argument("--stream", default="grid")
    ap.add_argument("--out", default=str(ROOT / "results" / "e29_run"))
    ap.add_argument("--sentences", type=int, default=0, help="pilot: cap training")
    ap.add_argument("--order", type=int, default=0,
                    help="override the dev-selected n-gram order")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    arm = f"ngram_{args.kind}"
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{arm}_s0_{args.stream}.json"
    if path.exists() and not args.force:
        print(f"{path.name} exists; use --force")
        return 0

    t0 = time.time()
    sents = R.load_stream(args.stream)
    if args.sentences:
        sents = sents[:args.sentences]
    tok = R.PieceTok("bpe") if args.kind == "units" else None
    order = args.order or A.ORDER
    dev_scores = None
    if not args.order and not args.sentences:
        order, dev_scores = select_order(args.kind, R.load_stream("grid"),
                                         R.dev_sentences())
    if args.kind == "units":
        seqs = [tok.encode(s)[0][:-1] for s in sents]
        lm = A.KNLM(order=order, vocab=len(tok.vocab)).fit(seqs)
        vocab = unk = None
    else:
        lm, vocab, unk = word_fit(sents, order)
    fit_s = round(time.time() - t0, 1)
    print(f"{arm}/{args.stream}: {len(sents)} sentences, fit {fit_s}s", flush=True)

    t1 = time.time()
    test = R.read_words(R.DATA / "lm_test.jsonl")
    if args.kind == "units":
        nll, chars = score_units(tok, lm, test)
    else:
        nll, chars = score_words(lm, vocab, unk, test)
    result = {"arm": arm, "seed": 0, "stream": args.stream, "steps": None,
              "deterministic": True, "sentences": len(sents), "lam": None,
              "params": None, "delta_params_pct": None,
              "train": {"seconds": fit_s, "sentences": len(sents),
                        "order": order, "discount": A.DISCOUNT,
                        "dev_scan": dev_scores,
                        "symbols": ("bpe_units" if args.kind == "units" else "words")},
              "C1_bpc": round(nll / chars, 4)}

    pairs = S.pair_rows(S.load_key())
    rec = sorted({p["word"] for p in S.build_recomb(pairs)["test"]})
    hold = sorted({p["word"] for p in S.build_stemhold(pairs)["test"]})
    if args.kind == "units":
        b1, c2 = item_bpc_units(tok, lm, rec), item_bpc_units(tok, lm, hold)
    else:
        b1, c2 = item_bpc_words(lm, vocab, unk, rec), item_bpc_words(lm, vocab, unk, hold)
    vals = [v for v in b1.values() if v is not None]
    result["B1_bpc"] = round(sum(vals) / len(vals), 4) if vals else None
    vals = [v for v in c2.values() if v is not None]
    result["C2_bpc"] = round(sum(vals) / len(vals), 4) if vals else None
    result["B1_per_item"], result["C2_per_item"] = b1, c2

    if args.kind == "units":
        hits = [int(complete(tok, lm, w) == w) for w in rec]
        result["B2_exact_match"] = round(sum(hits) / len(hits), 4)
        result["B2_items"] = len(hits)
        result["B2_hits"] = dict(zip(rec, hits))
    else:
        result["B2_exact_match"] = None      # A word n-gram cannot emit characters.
        result["B2_items"] = 0
        result["B2_hits"] = {}
    result["A1_gap"] = None                  # No learned representation to compare.
    result["A2_offset_cosine"] = None

    gold = {}
    for r in S.load_key():
        gold.setdefault(r["word"], r["split"])
    if args.kind == "units":
        seg = {w: tok.pieces(w) for w in gold}
    else:
        seg = {w: [w] for w in gold}
    result["boundary_f1_key"] = R.boundary_f1(seg, gold, sorted(gold))
    result["per_word_items"] = {"B1": len(rec), "C2": len(hold)}
    result["eval_seconds"] = round(time.time() - t1, 1)
    result["torch"] = torch.__version__
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("train", "B1_per_item", "C2_per_item", "B2_hits")},
                     indent=1))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
