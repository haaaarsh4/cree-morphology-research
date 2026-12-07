"""E30: train one system for one seed on one stream and score the endpoints.

    python cree_morphology/experiments/e30/e30_run.py --arm samds --seed 0 --stream grid --epochs 2

Systems (all at the same 1,028-unit vocabulary and 1.9M-parameter budget):

``bpe`` / ``unigram`` / ``morfessor``  E28's frozen payloads, as in E29.
``e29_r5``                             the frozen E29 chunker (its own tokenizer).
``samds``                              E30's slot-aware analogical MDL segmenter.
``samds_no_prop`` / ``samds_no_reuse`` its two primary ablations (γ = 0, μ = 0).

Budget is in **epochs**, not steps: E29's 4,000 steps were ~1 epoch and left
every neural arm behind a word n-gram, so the epoch count is the unit that is
reported.  The epoch count is the one frozen in ``docs/PREREGISTRATION_E30.md``.

Every endpoint function is imported from ``e29_run`` unchanged, so the numbers
are the same arithmetic as E29's.  The human key is read only in scoring.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_model as M  # noqa: E402
import cree_morphology.experiments.e29.e29_run as R  # noqa: E402
import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402
import cree_morphology.experiments.e30.e30_budget  # noqa: E402
import cree_morphology.experiments.e30.e30_samds as SAMDS  # noqa: E402
from cree_morphology.experiments.e28.e28_tok import load_payload, segment as e28_segment  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results"
OUT = RES / "e30_run"
TOK_DIR = RES / "e30_tokenizers"
E28_TOK = RES / "e28_tokenizers"

PAYLOADS = {
    "bpe": E28_TOK / "bpe.json",
    "unigram": E28_TOK / "unigram.json",
    "morfessor": E28_TOK / "morfessor.json",
    "samds": TOK_DIR / "samds.json",
    "samds_no_prop": TOK_DIR / "samds_no_prop.json",
    "samds_no_reuse": TOK_DIR / "samds_no_reuse.json",
}
TOKEN_ARMS = tuple(PAYLOADS)
CHUNK_ARMS = ("e29_r5", "char")
E30_ARMS = TOKEN_ARMS + CHUNK_ARMS
PRIMARY = ("bpe", "e29_r5", "samds", "samds_no_prop", "samds_no_reuse")
SECONDARY = ("unigram", "morfessor")


# Tokenizer for the payload arms
class E30Tok:
    """Same interface as E29's PieceTok, with SAMDS added to the dispatch."""

    def __init__(self, arm: str):
        self.arm = arm
        self.payload = load_payload(PAYLOADS[arm])
        pieces = list(self.payload["pieces"])
        assert len(pieces) == 1024 and len(set(pieces)) == 1024, (arm, len(pieces))
        self.vocab = [R.BOS, R.EOS, R.PAD, R.SPACE] + sorted(pieces)
        self.index = {p: i for i, p in enumerate(self.vocab)}
        assert len(self.index) == 1028

    def _pieces(self, word: str) -> list[str]:
        if self.payload["kind"] == "samds":
            return SAMDS.encode_word(word, self.payload)
        return e28_segment(word, self.payload)

    def encode(self, words) -> tuple[list[int], list[int]]:
        ids, chars = [self.index[R.BOS]], [0]
        for w in words:
            ids.append(self.index[R.SPACE])
            chars.append(1)
            for p in self._pieces(w):
                ids.append(self.index.get(p, self.index[R.SPACE]))
                chars.append(len(p))
        ids.append(self.index[R.EOS])
        chars.append(0)
        return ids[:R.BPE_UNIT_CTX], chars[:R.BPE_UNIT_CTX]

    def encode_word(self, word) -> tuple[list[int], list[int]]:
        ids, chars = [self.index[R.SPACE]], [1]
        for p in self._pieces(word):
            ids.append(self.index.get(p, self.index[R.SPACE]))
            chars.append(len(p))
        return ids, chars

    def pieces(self, word) -> list[str]:
        return self._pieces(word)


def build(arm: str, seed: int):
    if arm in PAYLOADS:
        return M.BpeLM(vocab=1028), E30Tok(arm)
    if arm == "e29_r5":
        return M.build_arm(arm, seed), None
    if arm == "char":
        return M.CharLM(192, R.CHAR_WINDOW), None
    raise SystemExit(f"unknown E30 arm {arm}")


# Scoring additions
def boundary_f1_weighted(seg: dict[str, list[str]], gold: dict[str, str],
                         weights: dict[str, int]) -> dict:
    """Type-level F1 (as E29) plus token-level F1 weighted by train frequency."""
    tp = fp = fn = wtp = wfp = wfn = 0
    for w, g in gold.items():
        p = seg.get(w)
        if p is None:
            continue
        gs, pos = set(), 0
        for part in [x for x in g.split("|") if x][:-1]:
            pos += len(part)
            gs.add(pos)
        ps, pos = set(), 0
        for part in p[:-1]:
            pos += len(part)
            ps.add(pos)
        tp += len(gs & ps)
        fp += len(ps - gs)
        fn += len(gs - ps)
        wt = weights.get(w, 0)
        wtp += wt * len(gs & ps)
        wfp += wt * len(ps - gs)
        wfn += wt * len(gs - ps)

    def f1(a, b, c):
        pr = a / (a + b) if a + b else 0.0
        rc = a / (a + c) if a + c else 0.0
        return round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0

    return {"f1": f1(tp, fp, fn), "precision": round(tp / (tp + fp), 4)
            if tp + fp else 0.0, "recall": round(tp / (tp + fn), 4)
            if tp + fn else 0.0,
            "token_f1": f1(wtp, wfp, wfn),
            "type_items": tp + fp + fn, "token_items": wtp + wfp + wfn}


def train_counts() -> collections.Counter:
    sents = R.read_words(DATA / "lm_train.jsonl")
    c: collections.Counter = collections.Counter()
    for s in sents:
        c.update(s)
    return c


# CLI
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=E30_ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stream", default="grid")
    ap.add_argument("--epochs", type=int, required=True,
                    help="frozen E30 budget in epochs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="20 steps, no endpoints")
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.arm}_s{args.seed}_{args.stream}_ep{args.epochs}"
    path = outdir / f"{tag}.json"
    if path.exists() and not args.force:
        print(f"{path.name} exists; use --force", flush=True)
        return 0

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    sents = R.load_stream(args.stream)
    steps = 20 if args.smoke else e30_budget.steps_for_epochs(len(sents),
                                                              args.epochs)
    print(f"{tag}: {len(sents)} sentences, {args.epochs} epochs = {steps} steps, "
          f"{device}", flush=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, tok = build(args.arm, args.seed)
    params = sum(p.numel() for p in model.parameters())
    delta = round(100 * (params - R.TARGET) / R.TARGET, 3)
    print(f"  params {params:,} ({delta:+.2f}% vs {R.TARGET:,})", flush=True)
    lam = 0.0
    if args.arm.startswith("e29_"):
        lam = float(json.loads((RES / "e29_lambda.json").read_text())["selected_lambda"])

    info = R.train(model, args.arm, tok, sents, steps, args.seed, device, lam)
    result = {"arm": args.arm, "seed": args.seed, "stream": args.stream,
              "epochs": args.epochs, "steps": steps,
              "sentences": len(sents), "params": params,
              "delta_params_pct": delta, "train": info,
              "device": str(device), "torch": torch.__version__,
              "lam": lam if args.arm.startswith("e29_") else None}
    if args.smoke:
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print("smoke ok ->", path.name)
        return 0

    if args.arm.startswith("e29_"):
        model.mdl = False
    t0 = time.time()
    test = R.read_words(DATA / "lm_test.jsonl")
    result["C1_bpc"] = round(R.bpc_text_bpe(model, tok, test, device)
                             if tok is not None else
                             R.bpc_text_chars(model, test, device), 4)
    if args.stream == "grid":
        dev = R.dev_sentences()
        result["dev_bpc"] = round(R.bpc_text_bpe(model, tok, dev, device)
                                  if tok is not None else
                                  R.bpc_text_chars(model, dev, device), 4)
    print(f"  C1 {result['C1_bpc']} ({time.time() - t0:.0f}s)", flush=True)

    pairs = S.pair_rows(S.load_key())
    rec_words = sorted({p["word"] for p in S.build_recomb(pairs)["test"]})
    hold_words = sorted({p["word"] for p in S.build_stemhold(pairs)["test"]})

    def item_bpc(words):
        out = {w: R.bpc_word(model, tok, w, device) for w in words}
        vals = [v for v in out.values() if v is not None]
        return (round(statistics.mean(vals), 4) if vals else None), out

    result["B1_bpc"], b1_items = item_bpc(rec_words)
    result["C2_bpc"], c2_items = item_bpc(hold_words)
    result["B1_per_item"] = b1_items
    result["C2_per_item"] = c2_items
    hits = [int(R.complete(model, tok, w, device) == w) for w in rec_words]
    result["B2_exact_match"] = round(sum(hits) / len(hits), 4)
    result["B2_items"] = len(hits)
    result["B2_hits"] = dict(zip(rec_words, hits))
    print(f"  B1 {result['B1_bpc']} C2 {result['C2_bpc']} "
          f"B2 {result['B2_exact_match']} ({time.time() - t0:.0f}s)", flush=True)

    strings = sorted({p["word"] for p in pairs} | {p["stem"] for p in pairs})
    result.update(R.a1_a2(R.word_reprs(model, args.arm, tok, strings, device), pairs))

    gold = {}
    for r in S.load_key():
        gold.setdefault(r["word"], r["split"])
    if tok is not None:
        seg = {w: tok.pieces(w) for w in gold}
    elif args.arm != "char":
        import copy
        segs = M.segment_words(copy.deepcopy(model).to("cpu"), list(gold), tau=0.5)
        seg = {w: [p.lstrip("▁") for p in ps if p.lstrip("▁")]
               for w, ps in zip(gold, segs)}
    else:
        seg = {}
    if seg:
        result["boundary_f1_key"] = boundary_f1_weighted(
            seg, gold, train_counts())
    else:
        result["boundary_f1_key"] = None
    result["eval_seconds"] = round(time.time() - t0, 1)

    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("train", "B1_per_item", "C2_per_item",
                                   "B2_hits")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
