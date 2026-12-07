"""E14 -- does training on FST-verified text help, at a matched token budget?

The model arms in E9/E12 see the whole corpus.  Only 26.9% of its word tokens can
be verified by the analyser, so most of the supervision is on forms whose
morphology is unknown.  If the tokenizer's morphological signal is being diluted
by unverifiable text, then training on clean text should help even when the
tokenizer is held fixed.

Design (pre-registered):

* **verified** corpus: training documents ranked by the share of their word
  tokens that are FST-verified types, taken in that order until 250,000 words.
  This is the cleanest ~24% of the corpus.  (A stricter 80%-per-document cut
  retains only 3.4% of tokens, too little to train a 1.9M-parameter model on; the
  share-based cut is the version that keeps the comparison informative.)
* **verifiedcontrol**: a uniformly random sample of documents from the *full*
  corpus, drawn until it reaches the verified corpus's exact token count.  Same
  tokenizer, same steps, same seed, same held-out test set; the only difference
  is which documents are seen.
* Tokenizer: the standard 600-merge BPE, copied under both arm names, so the
  comparison cannot be a tokenizer effect.
* Primary metric: held-out text BPC on the *full* test set (not filtered), which
  measures generalisation rather than fit to clean text.

The control matters: comparing a clean subset to the whole corpus would also
change the number of gradient updates per token and the domain mix.  Matched
token counts remove both.

    python cree_morphology/language_model/verified_text.py --build
    python cree_morphology/language_model/verified_text.py --arm verified --seed 0 --steps 4000
    python cree_morphology/language_model/verified_text.py --arm verified --seed 0 --eval
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cree_morphology.language_model.cree_lm_experiment as LM  # noqa: E402
from cree_morphology.common.fst_index import DATA, RESULTS, words_of  # noqa: E402

DERIVED = DATA / "derived"
DERIVED.mkdir(parents=True, exist_ok=True)
TARGET_TOKENS = 250_000
MIN_WORDS = 4
CONTROL_SEED = 7


def load_train_gold() -> set[str]:
    import gzip

    out = set()
    with gzip.open(RESULTS / "train_type_gold.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            out.add(json.loads(line)["word"])
    return out


def build() -> int:
    rows = [json.loads(l) for l in
            (DATA / "lm_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    verified = load_train_gold()
    docs = []
    for i, row in enumerate(rows):
        words = words_of(row["text"])
        if not words:
            continue
        share = sum(w in verified for w in words) / len(words)
        docs.append({"i": i, "row": row, "words": len(words), "share": share})

    eligible = [d for d in docs if d["words"] >= MIN_WORDS]
    eligible.sort(key=lambda d: (-d["share"], d["i"]))
    keep, target = [], 0
    for d in eligible:
        if target >= TARGET_TOKENS:
            break
        keep.append(d)
        target += d["words"]
    keep.sort(key=lambda d: d["i"])
    rng = random.Random(CONTROL_SEED)
    pool = list(docs)
    rng.shuffle(pool)
    control, got = [], 0
    for d in pool:
        if got >= target:
            break
        control.append(d)
        got += d["words"]
    control = sorted(control, key=lambda d: d["i"])

    for name, group in (("verified", keep), ("verifiedcontrol", control)):
        path = DERIVED / f"train_{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for d in group:
                fh.write(json.dumps(d["row"], ensure_ascii=False) + "\n")
        shutil.copyfile(RESULTS / "merges_standard.json",
                        RESULTS / f"merges_{name}.json")
        print(f"{name}: {len(group):,} docs, {sum(d['words'] for d in group):,} words",
              flush=True)

    stats = {
        "generated_by": "cree_morphology/language_model/verified_text.py",
        "selection": "documents ranked by verified token share until the token target",
        "target_tokens": TARGET_TOKENS,
        "min_words": MIN_WORDS,
        "mean_verified_share_selected": round(
            sum(d["share"] for d in keep) / max(1, len(keep)), 4),
        "mean_verified_share_eligible": round(
            sum(d["share"] for d in eligible) / max(1, len(eligible)), 4),
        "full_corpus": {"docs": len(docs), "words": sum(d["words"] for d in docs)},
        "verified": {"docs": len(keep), "words": target,
                     "share_of_corpus_words": round(
                         target / sum(d["words"] for d in docs), 4),
                     "min_doc_verified_share": round(min(d["share"] for d in keep), 4),
                     "max_doc_verified_share": round(max(d["share"] for d in keep), 4)},
        "control": {"docs": len(control), "words": got,
                    "mean_doc_verified_share": round(
                        sum(d["share"] for d in control) / max(1, len(control)), 4)},
        "token_budget_matched": got >= target,
        "note": "Control is a uniform random document sample matched on the number "
                "of word tokens, so only text quality differs.",
    }
    (RESULTS / "verified_corpus_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0


def corpus_sentences(arm: str) -> list[list[str]]:
    path = DERIVED / f"train_{arm}.jsonl"
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                words = words_of(json.loads(line)["text"])
                if words:
                    out.append(words)
    return out


def train(arm: str, seed: int, steps: int) -> None:
    torch.manual_seed(seed)
    LM.D_MODEL = 192
    train_sents, _ = LM.splits()          # for the vocabulary and the seen-type set
    corpus = corpus_sentences(arm)
    payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
    enc = LM.encoder_from(payload["merges"])
    train_types = {w for s in train_sents for w in s}
    index = LM.build_vocab(payload["merges"], train_sents)
    ckpt = RESULTS / f"model_{arm}_s{seed}.pt"

    encoded = [LM.encode_sent(s, enc, index, train_types)[0] for s in corpus]
    encoded = [e[:LM.CTX] for e in encoded]
    model, opt, step = LM.get_model(len(index), ckpt)
    model.train()
    t0 = time.time()
    for i in range(steps):
        batch = []
        for j in range(LM.BATCH):
            k = (step * LM.BATCH + j) % len(encoded)
            row = encoded[k]
            if len(row) < 3:
                row = [index[LM.BOS], index[LM.EOS]]
            batch.append(row)
        width = min(LM.CTX, max(len(r) for r in batch))
        x = torch.full((LM.BATCH, width), index[LM.PAD], dtype=torch.long)
        y = torch.full((LM.BATCH, width), -100, dtype=torch.long)
        for k, row in enumerate(batch):
            n = min(len(row), width)
            x[k, :n] = torch.tensor(row[:n])
            y[k, :n - 1] = torch.tensor(row[1:n])
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, len(index)), y[:, :width - 1].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if (i + 1) % 500 == 0:
            print(f"{arm} s{seed} step {step} loss {loss.item():.3f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "step": step, "arm": arm, "seed": seed}, ckpt)
    print(f"{arm} s{seed}: saved {ckpt.name}", flush=True)


def evaluate(arm: str, seed: int) -> None:
    LM.D_MODEL = 192
    train_sents, _ = LM.splits()
    payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
    index = LM.build_vocab(payload["merges"], train_sents)
    LM._REV = {i: t for t, i in index.items()}
    res = LM.evaluate(arm, seed)
    res["seed"] = seed
    (RESULTS / f"eval_{arm}_s{seed}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--arm", choices=["verified", "verifiedcontrol"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(min(32, torch.get_num_threads()))
    if args.build:
        return build()
    if not args.arm:
        ap.error("--build or --arm required")
    if args.steps:
        train(args.arm, args.seed, args.steps)
    if args.eval:
        evaluate(args.arm, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
