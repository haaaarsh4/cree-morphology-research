"""E29: observed item-level variance for the B2 word-completion endpoint.

    python cree_morphology/experiments/e29/e29_b2_power.py

B2 is exact-match word completion on the 80 `recomb` words: give the model the
first half of the word and greedily decode the rest.  Before any E29 run exists
there is no E29 variance, so this script measures the *variance structure* of
that task on the only real measurements available: the E28 BPE and Morfessor
LMs (10 seeds, `results/e28_models/`).  Those models answer the same question on
the same 80 words, so the discordance rate between two dictionary-free arms is
an observed quantity, not an assumption.

What it is used for
-------------------
The item-level paired bootstrap in the prereg needs a per-item variance.  This
script reports the observed variance of the paired per-item difference,
``Var(d_i)`` with ``d_i in {-1, 0, +1}``, and the resulting minimum detectable
effect at n = 80, 80% power, two-sided alpha = 0.05 - for the item-level
bootstrap and for the registered 10-seed paired t.  It does **not** predict B2:
E28 models were trained on the unfiltered corpus, so these accuracies are an
upper bound for a model that has seen the words.  Only the variance is reused.

No FST, no key beyond the split membership, nothing is trained.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_splits as S  # noqa: E402
from cree_morphology.experiments.e28.e28_lm import MODELS, PAYLOADS  # noqa: E402  (paths only)
from cree_morphology.experiments.e28.e28_lm import TinyLM  # noqa: E402
from cree_morphology.experiments.e28.e28_tok import load_payload, segment  # noqa: E402

RES = ROOT / "results"
BOS, EOS, PAD, SPACE = "<s>", "</s>", "<p>", "▁"
SEEDS = (0, 1, 2)
PAIRS = (("bpe", "bpe"), ("morfessor", "morfessor"))
Z_A, Z_B = 1.959964, 0.841621


def vocab_of(payload) -> tuple[list[str], dict[str, int]]:
    pieces = list(payload["pieces"])
    vocab = [BOS, EOS, PAD, SPACE] + sorted(pieces)
    return vocab, {p: i for i, p in enumerate(vocab)}


@torch.no_grad()
def complete_word(model, index, payload, word, max_pieces: int = 24) -> str:
    """Prefix = first half of the word; greedy piece decode; return the guess."""
    device = model.tok.weight.device
    half = max(1, len(word) // 2)
    prefix = word[:half]
    ids = [index[BOS], index[SPACE]]
    ids += [index.get(p, index[SPACE]) for p in segment(prefix, payload)]
    blocked = {index[BOS], index[EOS], index[PAD], index[SPACE]}
    out, step = "", 0
    while len(prefix) + len(out) < len(word) and step < max_pieces:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(x)[0, -1]
        for b in blocked:
            logits[b] = -float("inf")
        nxt = int(logits.argmax())
        piece = [p for p, i in index.items() if i == nxt][0]
        piece = piece.lstrip("▁")
        if not piece:
            break
        out += piece
        ids.append(nxt)
        step += 1
    return prefix + out


def load_arm(arm: str, seed: int):
    path = MODELS / f"{arm}_s{seed}.pt"
    if not path.exists():
        return None, None, None
    payload = load_payload(PAYLOADS / f"{arm}.json")
    vocab, index = vocab_of(payload)
    model = TinyLM(len(vocab)).to("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(path, map_location=model.tok.weight.device)["model"])
    model.eval()
    return model, index, payload

def mde(se: float, df: int | None = None) -> float:
    """(z_alpha/2 + z_beta) * SE, or the exact t version when df is given."""
    if df is None:
        return (Z_A + Z_B) * se
    from scipy import stats
    return (float(stats.t.ppf(0.975, df)) + float(stats.t.ppf(0.80, df))) * se


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    pairs = S.pair_rows(S.load_key())
    res = S.build_recomb(pairs)
    words = sorted({p["word"] for p in res["test"]})
    print(f"recomb held-out words: {len(words)}")

    acc: dict[str, list[float]] = {}
    per_item: dict[str, list[list[int]]] = {}
    for arm, _ in PAIRS:
        acc[arm], per_item[arm] = [], []
        for seed in SEEDS:
            model, index, payload = load_arm(arm, seed)
            if model is None:
                print(f"  {arm} s{seed}: MISSING")
                continue
            hits = []
            for w in words:
                guess = complete_word(model, index, payload, w)
                hits.append(int(guess == w))
            acc[arm].append(sum(hits) / len(hits))
            per_item[arm].append(hits)
            print(f"  {arm} s{seed}: exact match {acc[arm][-1]:.3f} on {len(words)} items")

    if len(acc["bpe"]) < 2 or len(acc["morfessor"]) < 2:
        print("not enough E28 models to measure discordance")
        return 1

    # Paired per-item differences, seed by seed.
    n_seed = min(len(per_item["bpe"]), len(per_item["morfessor"]))
    all_d, seed_delta = [], []
    for s in range(n_seed):
        d = [a - b for a, b in zip(per_item["morfessor"][s], per_item["bpe"][s])]
        all_d.extend(d)
        seed_delta.append(statistics.mean(d))
    discord = sum(1 for d in all_d if d) / len(all_d)
    var_d = statistics.pvariance(all_d) if len(all_d) > 1 else 0.25
    se_item = math.sqrt(var_d / len(words))

    rng = random.Random(29)
    boots = []
    for _ in range(4000):
        sample = [all_d[rng.randrange(len(all_d))] for _ in range(len(all_d))]
        boots.append(statistics.mean(sample))
    se_boot = statistics.stdev(boots)

    sd_seed = statistics.stdev(seed_delta) if len(seed_delta) > 1 else float("nan")
    se_seed = sd_seed / math.sqrt(10)          # Registered 10 seeds.
    out = {
        "items": len(words),
        "seeds_measurable": n_seed,
        "accuracy": {a: [round(v, 4) for v in acc[a]] for a in acc},
        "accuracy_mean": {a: round(statistics.mean(acc[a]), 4) for a in acc},
        "paired_delta_seeds": [round(v, 4) for v in seed_delta],
        "discordance_rate": round(discord, 4),
        "var_d_observed": round(var_d, 5),
        "se_item_analytic": round(se_item, 5),
        "se_item_bootstrap": round(se_boot, 5),
        "mde_item_bootstrap": round(mde(se_boot), 4),
        "mde_item_analytic": round(mde(se_item), 4),
        "sd_seed_delta": round(sd_seed, 4),
        "mde_seed_t9": round(mde(se_seed, df=9), 4),
        "note": ("variance only; E28 models saw these words, so accuracies are an "
                 "upper bound and are not a B2 prediction"),
    }
    (RES / "e29_b2_power.json").write_text(json.dumps(out, indent=2) + "\n",
                                           encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
