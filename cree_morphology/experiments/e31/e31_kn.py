"""E31: the deterministic LM block: KN-style n-gram over each arm's units.

    python cree_morphology/experiments/e31/e31_kn.py --arm bpe
    python cree_morphology/experiments/e31/e31_kn.py --all

Block K of the preregistration (§H).  One interpolated absolute-discounting
n-gram per arm, order chosen on the dev carve-out only, scored on:

* C1'  the document-disjoint test set (primary, E1/E2/E3/E6);
* the old E30 test set (the bridge row, explicitly not comparable);
* B1 / C2 the held-out-combination and held-out-stem words (secondary);
* the five key folds (E15/E16), grouped by stem.

The estimator is `e29_arch.KNLM`, reused unchanged, so E31's counting LM is
literally E29's.  One fit at the maximum order yields every lower order for
free: `counts[k]` is stored separately, and a model of order *o* only reads
`counts[0..o-1]`, so `view()` is the same estimator, not an approximation.
`tests/test_e31.py` checks a view against an independent fit.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_arch as A  # noqa: E402
import cree_morphology.experiments.e29.e29_model as M  # noqa: E402
import cree_morphology.experiments.e29.e29_ngram as NG  # noqa: E402
import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402

RES = ROOT / "results"
OUT = RES / "e31_kn"
ORDERS = (3, 4, 5, 6, 7)
MAX_ORDER = max(ORDERS)


def sequences(tok: L.Tok, sents) -> list[list[int]]:
    idx = tok.index
    return [tok.encode(s, index=idx)[0][:-1] for s in sents]     # drop EOS


def fit_max(tok: L.Tok, sents) -> A.KNLM:
    return A.KNLM(order=MAX_ORDER, vocab=len(tok.vocab)).fit(sequences(tok, sents))


def view(lm: A.KNLM, order: int) -> A.KNLM:
    """Same estimate, different order: the tables already carry every k."""
    v = A.KNLM(order=order, discount=lm.discount, vocab=lm.vocab)
    v.counts, v.totals, v._types = lm.counts, lm.totals, lm._types
    return v


def score(tok: L.Tok, lm: A.KNLM, sents) -> tuple[float, int]:
    nll = chars = 0.0
    hist = lm.order - 1
    for words in sents:
        ids, clen = tok.encode_word_seq(words)
        for t in range(1, len(ids)):
            nll += -lm.logp(tuple(ids[max(0, t - hist):t]), ids[t])
            chars += clen[t]
    return nll, int(chars)


def item_bpc(tok: L.Tok, lm: A.KNLM, words) -> dict[str, float | None]:
    out = {}
    hist = lm.order - 1
    for w in words:
        ids, clen = tok.encode_word(w)
        if len(ids) < 2:
            out[w] = None
            continue
        nll = sum(-lm.logp(tuple(ids[max(0, t - hist):t]), ids[t])
                  for t in range(1, len(ids)))
        chars = sum(clen[1:])
        out[w] = round(nll / chars, 6) if chars else None
    return out


def boundaries(pieces: list[str]) -> set[int]:
    pos, out = 0, set()
    for p in pieces[:-1]:
        pos += len(p)
        out.add(pos)
    return out


def f1_counts(tok: L.Tok, gold: dict[str, set[int]], words) -> list[tuple[int, int, int]]:
    rows = []
    for w in words:
        ps = boundaries(tok.pieces(w))
        g = gold.get(w, set())
        rows.append((len(g & ps), len(ps - g), len(g - ps)))
    return rows


def f1(rows) -> float:
    tp = sum(r[0] for r in rows)
    fp = sum(r[1] for r in rows)
    fn = sum(r[2] for r in rows)
    return round(2 * tp / (2 * tp + fp + fn), 4) if (tp or fp or fn) else 0.0


def key_f1(tok: L.Tok) -> dict:
    gold = L.key_gold()
    per = []
    for fold in L.key_folds():
        rows = f1_counts(tok, gold, fold)
        per.append({"words": len(fold), "f1": f1(rows)})
    allw = [w for fold in L.key_folds() for w in fold]
    return {"folds": per, "macro_f1": round(statistics.mean(p["f1"] for p in per), 4),
            "pooled_f1": f1(f1_counts(tok, gold, allw)), "words": len(allw)}


def run_arm(arm: str, st: dict, doc_docs, old_test) -> dict:
    doc_test = [d["words"] for d in doc_docs]
    t0 = time.time()
    tok = L.Tok(arm)
    print(f"[{arm}] fitting KN order {MAX_ORDER}", flush=True)
    lm = fit_max(tok, st["grid"])

    dev_scan = {}
    for o in ORDERS:
        nll, chars = score(tok, view(lm, o), st["dev"])
        dev_scan[o] = round(nll / chars, 4)
        print(f"  dev order {o}: {dev_scan[o]}", flush=True)
    order = min(dev_scan, key=lambda k: dev_scan[k])
    best = view(lm, order)
    print(f"  selected order {order}", flush=True)

    # Per-document parts, because the registered test is a document bootstrap.
    doc_items = []
    for d in doc_docs:
        n_, c_ = score(tok, best, [d["words"]])
        doc_items.append({"doc_id": d["doc_id"], "nll": n_, "chars": c_})
    nll = sum(x["nll"] for x in doc_items)
    chars = sum(x["chars"] for x in doc_items)
    nll_old, chars_old = score(tok, best, old_test)
    result = {"arm": arm, "order": order, "dev_scan": {str(k): v for k, v in dev_scan.items()},
              "vocab": len(tok.vocab), "train_sentences": len(st["grid"]),
              "c1_doc_bpc": round(nll / chars, 4), "c1_doc_chars": int(chars),
              "doc_items": doc_items,
              "c1_old_bpc": round(nll_old / chars_old, 4),
              "c1_old_chars": int(chars_old)}

    b1 = item_bpc(tok, best, st["recomb_words"])
    c2 = item_bpc(tok, best, st["stemhold_words"])
    vals = [v for v in b1.values() if v is not None]
    result["b1_bpc"] = round(statistics.mean(vals), 4) if vals else None
    vals = [v for v in c2.values() if v is not None]
    result["c2_bpc"] = round(statistics.mean(vals), 4) if vals else None
    result["b1_per_item"], result["c2_per_item"] = b1, c2

    hits = [int(NG.complete(tok, best, w) == w) for w in st["recomb_words"]]
    result["b2_exact_match"] = round(sum(hits) / len(hits), 4) if hits else None
    result["b2_items"] = len(hits)
    result["b2_hits"] = dict(zip(st["recomb_words"], hits))

    f1res = key_f1(tok)
    result["boundary_f1"] = f1res
    result["pieces_per_word"] = round(
        sum(len(tok.pieces(w)) for w in st["recomb_words"]) / max(1, len(st["recomb_words"])), 4)
    result["seconds"] = round(time.time() - t0, 1)
    print(f"[{arm}] C1' {result['c1_doc_bpc']} old {result['c1_old_bpc']} "
          f"f1 {f1res['macro_f1']} ({result['seconds']}s)", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    arms = L.ALL_ARMS if args.all else ((args.arm,) if args.arm else ())
    if not arms:
        raise SystemExit("pass --arm NAME or --all")

    st = L.streams()
    split = L.build_docsplit()
    doc_docs = split["test"]
    doc_test = [d["words"] for d in doc_docs]
    old_test = L.old_test_sentences()
    print(f"doc-disjoint test: {len(doc_test)} sentences "
          f"(removed {split['audit']['removed_test_sentences']}), "
          f"old E30 test: {len(old_test)}", flush=True)

    for arm in arms:
        path = OUT / f"{arm}.json"
        if path.exists() and not args.force:
            print(f"{arm}: exists, skipping", flush=True)
            continue
        res = run_arm(arm, st, doc_docs, old_test)
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
