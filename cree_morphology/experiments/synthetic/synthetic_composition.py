"""Controlled test: does boundary-aligned tokenization help unseen morpheme combinations?

Motivation
----------
In the real Cree corpus 25.6% of held-out word tokens are forms never seen in
training, and 74.9% of those unseen forms share both a 6-character stem and a
suffix with training words (0.9% under a shuffled-letter control). That shows
unseen forms are built from seen material; it does not show that tokenization is
what makes them hard to learn. Two 2025-2026 papers argue tokenization may not
be the bottleneck at all. So the causal step is tested where ground truth is
known, before any GPU ablation.

Task
----
A small artificial language with concatenative morphology:

    word = prefix + stem + suffix

The prompt names the person (prefix) and the feature (suffix) explicitly, then
gives the stem:  <p_ni> <f_ak> ▁ maskw →  nimaskwak

Every prefix, stem and suffix occurs in training. What is held out is *specific
stem-suffix pairs*: the model must produce `maskw+ak` having seen `maskw+in` and
`sîp+ak`. The target is determined by the prompt (feature token -> suffix), so
the task is learnable in principle and the only question is whether the model
can recombine familiar morphemes into an unfamiliar combination.

Four tokenizations of the same strings, same model, same steps, same seeds:

    char         characters
    bpe          standard BPE learned on the training words
    bpe_barrier  BPE whose merges cannot cross a morpheme boundary (constraint
                 during learning only; inference on unmarked words, as in
                 MorphBPE)
    mor          one token per morpheme (oracle upper bound, not a method)

The interesting comparison is `bpe` vs `bpe_barrier`. If boundary alignment
helps generalization, the barrier condition wins at matched vocabulary; if they
tie, the mechanism is not there at this scale, and the report says so.

Scope: synthetic mechanism probe, not a Cree result. `--malformed` in the first
version of this file gave 0% for every condition because the suffix was not a
function of the context (only the stem was shown, and the stem does not determine
which suffix the held-out pair uses). That was a task-design error, recorded in
FAILURE_ANALYSIS.md; this version fixes it by naming the feature.

    python tools/cree_synthetic_composition.py --seeds 3 --steps 1500
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results"

PREFIXES = ["ni", "ki", "wa", "ta"]
STEMS = ["maskw", "sîp", "nîpy", "astotin", "mîcis", "wâpam", "kisk", "pim"]
SUFFIXES = ["ak", "in", "êw", "ât", "is"]

BOS, EOS, PAD, SEP, SPACE = "<s>", "</s>", "<p>", "=>", "▁"
BARRIER = "|"
PERSON = {p: f"<p_{p}>" for p in PREFIXES}
FEATURE = {f: f"<f_{f}>" for f in SUFFIXES}


def segment(word: str) -> list[str]:
    for p in PREFIXES:
        if word.startswith(p):
            rest = word[len(p):]
            for s in sorted(STEMS, key=len, reverse=True):
                if rest.startswith(s):
                    f = rest[len(s):]
                    if f in SUFFIXES:
                        return [p, s, f]
    raise ValueError(f"unsegmentable: {word}")


def build_split(holdout_frac: float = 0.25, seed: int = 0):
    rng = random.Random(seed)
    pairs = [(s, f) for s in STEMS for f in SUFFIXES]
    rng.shuffle(pairs)
    held = set(pairs[: int(len(pairs) * holdout_frac)])
    train = [(p, s, f) for s, f in pairs if (s, f) not in held for p in PREFIXES]
    test = [(p, s, f) for s, f in sorted(held) for p in PREFIXES]
    return train, test, held


def  learn_bpe(words: list[str], n_merges: int, barrier: bool) -> list[tuple[str, str]]:
    counts = collections.Counter(words)
    seqs = {}
    for w in counts:
        units, first = [], True
        if barrier:
            for part in segment(w):
                if not first:
                    units.append(BARRIER)
                units.extend(part)
                first = False
        else:
            units = list(w)
        seqs[w] = units

    pair_counts = collections.Counter()
    pair_words = collections.defaultdict(set)
    for w, seq in seqs.items():
        for a, b in zip(seq, seq[1:]):
            if a == BARRIER or b == BARRIER:
                continue
            pair_counts[(a, b)] += counts[w]
            pair_words[(a, b)].add(w)

    merges = []
    for _ in range(n_merges):
        if not pair_counts:
            break
        pair, _freq = pair_counts.most_common(1)[0]
        merges.append(pair)
        new = pair[0] + pair[1]
        for w in pair_words.pop(pair, []):
            seq = seqs[w]
            for a, b in zip(seq, seq[1:]):
                if a == BARRIER or b == BARRIER:
                    continue
                pair_counts[(a, b)] -= counts[w]
                if pair_counts[(a, b)] <= 0:
                    del pair_counts[(a, b)]
            out, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                    out.append(new)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seqs[w] = out
            for a, b in zip(out, out[1:]):
                if a == BARRIER or b == BARRIER:
                    continue
                pair_counts[(a, b)] += counts[w]
                pair_words[(a, b)].add(w)
    return merges


def apply_bpe(word: str, rank: dict) -> list[str]:
    units = list(word)
    while True:
        best = None
        for i in range(len(units) - 1):
            r = rank.get((units[i], units[i + 1]))
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            return units
        i = best[1]
        units[i:i + 2] = [units[i] + units[i + 1]]


def make_tokenizer(kind: str, train_words: list[str]):
    if kind == "char":
        return lambda w: list(w)
    if kind == "mor":
        # A bare stem is one morpheme; a full word is three.
        def encode(word: str) -> list[str]:
            try:
                return segment(word)
            except ValueError:
                return [word]
        return encode
    if kind == "bpe":
        rank = {p: i for i, p in enumerate(learn_bpe(train_words, 30, False))}
        return lambda w: apply_bpe(w, rank)
    if kind == "bpe_barrier":
        rank = {p: i for i, p in enumerate(learn_bpe(train_words, 30, True))}
        return lambda w: apply_bpe(w, rank)
    raise ValueError(kind)


def example(person: str, stem: str, suffix: str, enc):
    """Prompt tokens, target tokens. Only the target is scored."""
    prompt = [BOS, PERSON[person], FEATURE[suffix], SPACE] + enc(stem) + [SEP]
    target = enc(person + stem + suffix) + [EOS]
    return prompt, target


class  LM(nn.Module):
    def __init__(self, vocab: int, emb: int = 64, hidden: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.rnn = nn.GRU(emb, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, x):
        return self.head(self.rnn(self.emb(x))[0])


def run(kind: str, train, test, seed: int, steps: int):
    torch.manual_seed(seed)
    random.seed(seed)
    train_words = [p + s + f for p, s, f in train]
    enc = make_tokenizer(kind, train_words)

    pairs = [example(p, s, f, enc) for p, s, f in train]
    specials = [BOS, EOS, PAD, SEP, SPACE] + list(PERSON.values()) + list(FEATURE.values())
    vocab = specials + sorted({t for pr, tg in pairs for t in pr + tg if t not in specials})
    index = {t: i for i, t in enumerate(vocab)}
    model = LM(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def batch(rows, size, rng):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in range(0, len(order), size):
            chunk = [rows[j] for j in order[i:i + size]]
            width = max(len(pr) + len(tg) - 1 for pr, tg in chunk)
            x = torch.full((len(chunk), width), 0, dtype=torch.long)
            y = torch.full((len(chunk), width), -100, dtype=torch.long)
            for k, (pr, tg) in enumerate(chunk):
                seq = [index[t] for t in pr + tg[:-1]]
                x[k, :len(seq)] = torch.tensor(seq)
                # only the target tokens are scored
                y[k, len(pr) - 1: len(pr) - 1 + len(tg)] = torch.tensor([index[t] for t in tg])
            yield x, y

    rng = random.Random(seed)
    step = 0
    final_loss = float("nan")
    while step < steps:
        for x, y in batch(pairs, 32, rng):
            loss = loss_fn(model(x).reshape(-1, len(vocab)), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            final_loss = float(loss.detach())
            step += 1
            if step >= steps:
                break

    # Greedy decode the whole word form. 40 test words per condition.
    model.eval()
    exact = 0
    with torch.no_grad():
        for p, s, f in test:
            prompt, _ = example(p, s, f, enc)
            ids = [index[t] for t in prompt]
            out = []
            for _ in range(16):
                logits = model(torch.tensor([ids]))[0, -1]
                nxt = int(logits.argmax())
                if nxt == index[EOS]:
                    break
                out.append(vocab[nxt])
                ids.append(nxt)
            exact += int("".join(out) == p + s + f)

    return {"tokenizer": kind, "seed": seed, "vocab": len(vocab),
            "final_train_loss": round(final_loss, 3),
            "word_exact_match": round(exact / max(1, len(test)), 4),
            "tokens_per_word": round(sum(len(enc(w)) for w in train_words) /
                                     max(1, len(train_words)), 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    args = ap.parse_args()

    train, test, held = build_split()
    print(f"train combinations={len(train)} test combinations={len(test)} "
          f"held-out stem-suffix pairs={len(held)}")

    rows = []
    for kind in ("char", "bpe", "bpe_barrier", "mor"):
        for seed in range(args.seeds):
            res = run(kind, train, test, seed, args.steps)
            rows.append(res)
            print(f"  {kind:12s} seed {seed}: exact {res['word_exact_match']:.3f}  "
                  f"loss {res['final_train_loss']:.2f}  vocab {res['vocab']}  "
                  f"{res['tokens_per_word']} tok/word", flush=True)

    summary = {}
    for kind in ("char", "bpe", "bpe_barrier", "mor"):
        vals = [r["word_exact_match"] for r in rows if r["tokenizer"] == kind]
        summary[kind] = {"mean": round(sum(vals) / len(vals), 4),
                         "min": min(vals), "max": max(vals), "n": len(vals)}

    result = {"design": "synthetic concatenative morphology; prompt names person and "
                        "feature; held-out stem-suffix pairs; same GRU under each tokenization",
              "steps": args.steps, "seeds": args.seeds,
              "held_out_pairs": sorted("+".join(p) for p in held),
              "runs": rows, "summary": summary}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "synthetic_composition.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n== full-word exact match on held-out morpheme combinations ==")
    for k, v in summary.items():
        print(f"  {k:12s} mean {v['mean']:.3f}  range [{v['min']:.3f}, {v['max']:.3f}]")
    print("wrote", (OUT / "synthetic_composition.json").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
