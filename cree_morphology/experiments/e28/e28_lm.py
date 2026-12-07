"""E28: train one tiny Cree LM for one arm and one seed; evaluate BPC.

    python cree_morphology/experiments/e28/e28_lm.py --arm bpe --seed 0

Every arm gets the same 1,028-token vocabulary, the same model shape and the
same sentence order.  The script refuses to train if the vocabulary is not
1,028 or the measured parameter count differs from the reference by >0.5%.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pickle
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e28.e28_tok import load_payload, sample_unigram, segment  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "results"
MODELS = RES / "e28_models"
RUNS = RES / "e28_lm"
PAYLOADS = RES / "e28_tokenizers"
BOS, EOS, PAD, SPACE = "<s>", "</s>", "<p>", "▁"
CTX = 128
D_MODEL = 188
N_HEAD = 4
N_LAYER = 4
BATCH = 16
LR = 3e-4
REFERENCE_PARAMS = 1931136
DEVICE = "cuda"
TOLERANCE = 0.005
CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")


def read_sentences(path: Path):
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            words = []
            for raw in json.loads(line)["text"].split():
                w = CLEAN.sub("", raw).lower()
                if len(w) > 1:
                    words.append(w)
            if words:
                out.append(words)
    return out


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.attn = nn.MultiheadAttention(D_MODEL, N_HEAD, batch_first=True)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, 4 * D_MODEL), nn.GELU(),
                                 nn.Linear(4 * D_MODEL, D_MODEL))

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.tok = nn.Embedding(vocab, D_MODEL)
        self.pos = nn.Embedding(CTX, D_MODEL)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.register_buffer("mask", torch.triu(
            torch.full((CTX, CTX), float("-inf")), diagonal=1), persistent=False)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))[None]
        for b in self.blocks:
            h = b(h, self.mask[:x.shape[1], :x.shape[1]])
        return self.head(self.ln(h))


def encode_sent(words, payload, index, cache, train_types):
    ids, chars, unseen_flags = [index[BOS]], [0], [False]
    for w in words:
        ids.append(index[SPACE])
        chars.append(1)
        unseen_flags.append(False)
        pieces = cache.get(w)
        if pieces is None:
            pieces = segment(w, payload)
            cache[w] = pieces
        u = w not in train_types
        for p in pieces:
            ids.append(index.get(p, index[SPACE]))
            chars.append(len(p))
            unseen_flags.append(u)
    ids.append(index[EOS])
    chars.append(0)
    unseen_flags.append(False)
    return ids, chars, unseen_flags


@torch.no_grad()
def evaluate(model, sents, payload, index, train_types, cache):
    model.eval()
    nll = nll_unseen = 0.0
    chars = chars_unseen = 0
    correct = correct_unseen = total = total_unseen = 0
    prepared = []
    for words in sents:
        ids, clen, uflags = encode_sent(words, payload, index, cache, train_types)
        ids, clen, uflags = ids[:CTX], clen[:CTX], uflags[:CTX]
        if len(ids) >= 3:
            prepared.append((ids, clen, uflags))
    for start in range(0, len(prepared), 32):
        chunk = prepared[start:start + 32]
        width = max(len(ids) for ids, _c, _u in chunk)
        x = torch.full((len(chunk), width - 1), index[PAD], dtype=torch.long,
                       device=DEVICE)
        for k, (ids, _c, _u) in enumerate(chunk):
            x[k, :len(ids) - 1] = torch.tensor(ids[:-1], device=DEVICE)
        logits = model(x)
        logp = F.log_softmax(logits, dim=-1)
        for k, (ids, clen, uflags) in enumerate(chunk):
            for t in range(len(ids) - 1):
                gold = ids[t + 1]
                lp = float(logp[k, t, gold])
                nll += -lp
                chars += clen[t + 1]
                total += 1
                correct += int(int(logits[k, t].argmax()) == gold)
                if uflags[t + 1]:
                    nll_unseen += -lp
                    chars_unseen += clen[t + 1]
                    total_unseen += 1
                    correct_unseen += int(int(logits[k, t].argmax()) == gold)
    return {"bpc_all": nll / chars if chars else None,
            "bpc_unseen": nll_unseen / chars_unseen if chars_unseen else None,
            "chars": chars, "chars_unseen": chars_unseen, "tokens": total,
            "next_token_acc": correct / total if total else None,
            "next_token_acc_unseen": correct_unseen / total_unseen if total_unseen else None}


@torch.no_grad()
def evaluate_words(model, words, payload, index, cache):
    """Per-item BPC in isolation: BOS + pieces(word)."""
    model.eval()
    rows = []
    seqs = []
    for w in words:
        pieces = cache.get(w)
        if pieces is None:
            pieces = segment(w, payload)
            cache[w] = pieces
        seqs.append((w, pieces, [index[BOS]] +
                     [index.get(p, index[SPACE]) for p in pieces]))
    for start in range(0, len(seqs), 64):
        chunk = seqs[start:start + 64]
        width = max(len(ids) for _w, _p, ids in chunk)
        x = torch.full((len(chunk), width - 1), index[PAD], dtype=torch.long,
                       device=DEVICE)
        for k, (_w, _p, ids) in enumerate(chunk):
            x[k, :len(ids) - 1] = torch.tensor(ids[:-1], device=DEVICE)
        logp = F.log_softmax(model(x), dim=-1)
        for k, (w, pieces, ids) in enumerate(chunk):
            nll = 0.0
            for t, gold in enumerate(ids[1:]):
                nll += -float(logp[k, t, gold])
            chars = sum(len(p) for p in pieces)
            rows.append({"word": w, "pieces": len(pieces), "chars": chars,
                         "nll": nll, "bpc": nll / chars if chars else None})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    global DEVICE
    DEVICE = args.device
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    MODELS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    payload = load_payload(PAYLOADS / f"{args.arm}.json")
    pieces = list(payload["pieces"])
    assert len(pieces) == 1024 and len(set(pieces)) == 1024, len(pieces)
    vocab = [BOS, EOS, PAD, SPACE] + sorted(pieces)
    index = {p: i for i, p in enumerate(vocab)}
    assert len(index) == 1028, len(index)

    model = TinyLM(len(index)).to(DEVICE)
    params = sum(p.numel() for p in model.parameters())
    assert abs(params - REFERENCE_PARAMS) / REFERENCE_PARAMS <= TOLERANCE, params

    train = read_sentences(DATA / "lm_train.jsonl")
    test = read_sentences(DATA / "lm_test.jsonl")
    train_types = {w for s in train for w in s}
    bench = [json.loads(line)["word"] for line in
             (DATA / "gold/gold_heldout_benchmark.jsonl").open(encoding="utf-8")
             if line.strip()]

    cache_file = RES / "e28_cache" / f"{args.arm}.pkl"
    if cache_file.exists():
        with cache_file.open("rb") as fh:
            cache = pickle.load(fh)
    else:
        cache = {}
    encoded = []
    for words in train:
        ids, _c, _u = encode_sent(words, payload, index, cache, train_types)
        encoded.append(ids[:CTX])
    print(f"{args.arm} s{args.seed}: {len(encoded)} sentences, vocab {len(index)}, "
          f"params {params}, pieces {len(pieces)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    model.train()
    t0 = time.time()
    rng = random.Random(1000 + args.seed)
    sampling = args.arm == "unigram_sample"
    alpha = float(payload.get("alpha", 0.1))

    for step in range(args.steps):
        batch = []
        for j in range(BATCH):
            k = (step * BATCH + j) % len(encoded)
            row = encoded[k]
            if sampling:
                words = train[k]
                ids = [index[BOS]]
                for w in words:
                    ids.append(index[SPACE])
                    ids.extend(index.get(p, index[SPACE])
                               for p in sample_unigram(w, payload["logp"], alpha, rng))
                ids.append(index[EOS])
                row = ids[:CTX]
            if len(row) < 3:
                row = [index[BOS], index[EOS]]
            batch.append(row)
        width = min(CTX, max(len(r) for r in batch))
        x = torch.full((BATCH, width), index[PAD], dtype=torch.long, device=DEVICE)
        y = torch.full((BATCH, width), -100, dtype=torch.long, device=DEVICE)
        for k, row in enumerate(batch):
            n = min(len(row), width)
            x[k, :n] = torch.tensor(row[:n], device=DEVICE)
            y[k, :n - 1] = torch.tensor(row[1:n], device=DEVICE)
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, len(index)),
                               y[:, :width - 1].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 250 == 0:
            print(f"  step {step + 1} loss {loss.item():.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)

    out = {"arm": args.arm, "seed": args.seed, "steps": args.steps,
           "vocab": len(index), "pieces": len(pieces), "params": params,
           "reference_params": REFERENCE_PARAMS,
           "param_diff": round((params - REFERENCE_PARAMS) / REFERENCE_PARAMS, 6)}
    out["text"] = evaluate(model, test, payload, index, train_types, cache)
    out["benchmark"] = evaluate_words(model, bench, payload, index, cache)
    out["benchmark_summary"] = {
        "items": len(out["benchmark"]),
        "bpc": round(sum(r["nll"] for r in out["benchmark"]) /
                     sum(r["chars"] for r in out["benchmark"]), 4),
        "pieces_per_word": round(sum(r["pieces"] for r in out["benchmark"]) /
                                 len(out["benchmark"]), 3),
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{args.arm}_s{args.seed}.json").write_text(
        json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.save({"model": model.state_dict(), "arm": args.arm,
                "seed": args.seed}, MODELS / f"{args.arm}_s{args.seed}.pt")
    print(f"{args.arm} s{args.seed}: text {out['text']} "
          f"bench {out['benchmark_summary']} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
