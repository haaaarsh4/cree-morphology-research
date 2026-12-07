"""B3: in-context prediction of FST-validated unseen word forms.

Each of the 1,578 benchmark items is placed in a held-out sentence in a slot whose
original word has the same POS. The model encodes the prefix and the target, and
only the target's characters are scored (`bpc_target`); the same prefix with the
original word gives `bpc_control`. Their difference is the cost of morphological
novelty in an otherwise identical context.

The prefix budget is the same in both conditions and scores are bits per
character, so arms with different segmentations are comparable. A no-context
`bare` condition is reported for reference.

    python cree_morphology/evaluation/benchmark_eval.py --arm standard --seed 0
    python cree_morphology/evaluation/benchmark_eval.py --aggregate
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cree_morphology.language_model.cree_lm_experiment as LM  # noqa: E402
from cree_morphology.common.fst_index import RESULTS, FSTIndex, pos_of  # noqa: E402

ARMS = ["standard", "barrier", "fstbarrier", "morphvocab", "fstseg",
        "standard2k", "standard1024", "morphvocab1024", "standard4096",
        "morphvocab4096",         "standard1024_4k", "morphvocab1024_4k",
        "morphvocab_allo", "verified", "verifiedcontrol",
        "induced1024", "induced4096", "induced1024_4k",
        "standard1024_fine", "standard1024_fine_4k",
        "induced_fert", "induced_fert_4k",
        "standard1024_drop", "standard1024_drop_4k",
        "morphhybrid1024", "morphhybrid1024_4k",
        "morphallo1024", "morphallo1024_4k",
        "swap_standard1024_4k", "swap_hybrid1024_4k"]


def load_benchmark() -> list[dict]:
    p = RESULTS / "unseen_form_benchmark.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_pool() -> dict:
    with gzip.open(RESULTS / "context_pool.json.gz", "rt", encoding="utf-8") as fh:
        return json.load(fh)


def setup(arm: str) -> None:
    if "1024" in arm or "fert" in arm:
        LM.D_MODEL = 188
    elif "4096" in arm:
        LM.D_MODEL = 160
    else:
        LM.D_MODEL = 192
    if arm != "fstseg":
        LM._FST_SEGMENTER = None
        return
    fst = FSTIndex()

    def _seg(word: str):
        gold = fst.analyse(word)
        return [m for m in gold["segmented"].split("|") if m] if gold else None

    LM._FST_SEGMENTER = _seg


def pick_slot(word: str, pos: str, pool: dict, by_pos: dict) -> dict | None:
    cands = by_pos.get(pos) or by_pos.get("_all")
    if not cands:
        return None
    # Deterministic choice: the same 1,578 items get the same slots in every arm.
    h = sum((i + 1) * ord(c) for i, c in enumerate(word))
    return cands[h % len(cands)]


def build_context_seq(enc, index, sent: list[str], slot_idx: int, replacement: str,
                      limit: int):
    """Prefix + replacement, trimmed from the left to fit the context window."""
    ids, cl = [index[LM.BOS]], [0]
    for w in sent[:slot_idx]:
        ids.append(index[LM.SPACE])
        cl.append(1)
        for p in enc(w):
            ids.append(index[p])
            cl.append(len(p))
    if len(ids) > limit:
        ids, cl = ids[-limit:], cl[-limit:]
    ids.append(index[LM.SPACE])
    cl.append(1)
    start = len(ids)
    for p in enc(replacement):
        ids.append(index[p])
        cl.append(len(p))
    ids.append(index[LM.EOS])
    cl.append(0)
    return ids, cl, start


def build_bare_seq(enc, index, word: str):
    ids, cl = [index[LM.BOS], index[LM.SPACE]], [0, 1]
    for p in enc(word):
        ids.append(index[p])
        cl.append(len(p))
    ids.append(index[LM.EOS])
    cl.append(0)
    return ids, cl, 2


@torch.no_grad()
def score(model, seqs, starts, clens, index, batch: int = 32):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    nll = [0.0] * len(seqs)
    chars = [0.0] * len(seqs)
    for lo in range(0, len(order), batch):
        part = order[lo:lo + batch]
        width = max(len(seqs[j]) for j in part) - 1
        x = torch.full((len(part), width), index[LM.PAD], dtype=torch.long)
        y = torch.zeros((len(part), width), dtype=torch.long)
        w = torch.zeros((len(part), width))
        for k, j in enumerate(part):
            s = seqs[j]
            n = len(s) - 1
            x[k, :n] = torch.tensor(s[:-1])
            y[k, :n] = torch.tensor(s[1:])
            for t in range(starts[j], len(s)):
                w[k, t - 1] = clens[j][t]
        logits = model(x)
        logp = F.log_softmax(logits, dim=-1)
        picked = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        # `picked` is one log-probability per *token*; the binary mask selects the
        # scored span. Character counts are the denominator only, never a weight:
        # multiplying a token's nll by its length double-counts long pieces and
        # biases the comparison toward fine-grained tokenizers.
        mask = (w > 0).to(w.dtype)
        per_item = -(picked * mask).sum(dim=1)
        for k, j in enumerate(part):
            nll[j] = per_item[k].item()
            chars[j] = w[k].sum().item()
    return nll, chars


def bpc(nll, chars) -> float:
    return sum(nll) / max(1e-9, sum(chars)) / math.log(2)


def run(arm: str, seed: int) -> dict:
    setup(arm)
    torch.set_num_threads(min(32, torch.get_num_threads()))
    train_sents, _ = LM.splits()
    payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
    enc = LM.encoder_from(payload["merges"], active=LM.active_from(payload),
                          dropout=payload.get("dropout", 0.0))
    index = LM.build_vocab(payload["merges"], train_sents)
    model, _, step = LM.get_model(len(index), RESULTS / f"model_{arm}_s{seed}.pt")
    model.eval()

    items = load_benchmark()
    pool = load_pool()
    by_pos: dict[str, list[dict]] = collections.defaultdict(list)
    for s in pool["slots"]:
        by_pos[s["pos"]].append(s)
    by_pos["_all"] = pool["slots"]

    rows = []
    skipped = 0
    for it in items:
        pos = pos_of(it["analysis"])
        slot = pick_slot(it["word"], pos, pool, by_pos)
        if slot is None:
            skipped += 1
            continue
        sent = pool["sentences"][slot["sent"]]
        # Identical prefix budget for both conditions, so the pairing is exact.
        n_t = len(enc(it["word"]))
        n_c = len(enc(slot["word"]))
        limit = max(8, LM.CTX - 3 - max(n_t, n_c))
        t_ids, t_cl, t_start = build_context_seq(
            enc, index, sent, slot["idx"], it["word"], limit)
        c_ids, c_cl, c_start = build_context_seq(
            enc, index, sent, slot["idx"], slot["word"], limit)
        rows.append({"word": it["word"], "pos": pos, "context_pos": slot["pos"],
                     "slot": f"{slot['sent']}:{slot['idx']}",
                     "control": slot["word"], "n_bounds": it["n_morph_boundaries"],
                     "length": it["length"], "t_ids": t_ids, "t_cl": t_cl,
                     "t_start": t_start, "c_ids": c_ids, "c_cl": c_cl,
                     "c_start": c_start})

    nll_t, ch_t = score(model, [r["t_ids"] for r in rows], [r["t_start"] for r in rows],
                        [r["t_cl"] for r in rows], index)
    nll_c, ch_c = score(model, [r["c_ids"] for r in rows], [r["c_start"] for r in rows],
                        [r["c_cl"] for r in rows], index)
    bare = [build_bare_seq(enc, index, r["word"]) for r in rows]
    nll_b, ch_b = score(model, [b[0] for b in bare], [b[2] for b in bare],
                        [b[1] for b in bare], index)

    out_rows = []
    for i, r in enumerate(rows):
        out_rows.append({
            "word": r["word"], "pos": r["pos"], "n_bounds": r["n_bounds"],
            "length": r["length"], "control": r["control"], "slot": r["slot"],
            "nll_target": round(nll_t[i], 6), "chars_target": ch_t[i],
            "nll_control": round(nll_c[i], 6), "chars_control": ch_c[i],
            "nll_bare": round(nll_b[i], 6), "chars_bare": ch_b[i],
        })

    res = {
        "arm": arm, "seed": seed, "final_step": step, "vocab": len(index),
        "items": len(out_rows), "skipped": skipped,
        "bpc_target": round(bpc(nll_t, ch_t), 4),
        "bpc_control": round(bpc(nll_c, ch_c), 4),
        "unseen_penalty": round(bpc(nll_t, ch_t) - bpc(nll_c, ch_c), 4),
        "bpc_bare": round(bpc(nll_b, ch_b), 4),
        "distinct_contexts": len({r["control"] for r in out_rows}),
        "mean_pieces_per_benchmark_word": round(
            sum(len(enc(r["word"])) for r in out_rows) / max(1, len(out_rows)), 3),
        "rows": out_rows,
    }
    (RESULTS / f"bench_{arm}_s{seed}.json").write_text(json.dumps(res, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    return res


def per_item_bpc(blob: dict, cond: str) -> list[float]:
    if cond == "target":
        return [r["nll_target"] / r["chars_target"] / math.log(2) for r in blob["rows"]]
    if cond == "control":
        return [r["nll_control"] / r["chars_control"] / math.log(2) for r in blob["rows"]]
    return [r["nll_bare"] / r["chars_bare"] / math.log(2) for r in blob["rows"]]


def bootstrap_diff(a: list[float], b: list[float], n_boot: int = 2000,
                   seed: int = 31, groups: list[str] | None = None) -> dict:
    """Paired bootstrap over items, or over context slots when given.

    Several items can share one sentence slot (there are 644 verb slots for 1,162
    verb items), so items are not independent. Resampling slots is the conservative
    choice.
    """
    rng = random.Random(seed)
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    means = []
    if groups is None:
        for _ in range(n_boot):
            means.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    else:
        by_group: dict[str, list[float]] = collections.defaultdict(list)
        for g, v in zip(groups, d):
            by_group[g].append(v)
        keys = list(by_group)
        for _ in range(n_boot):
            picked = [keys[rng.randrange(len(keys))] for _ in keys]
            vals = [v for k in picked for v in by_group[k]]
            means.append(sum(vals) / len(vals))
    means.sort()
    return {"mean": round(sum(d) / n, 4),
            "ci95": [round(means[int(0.025 * n_boot)], 4),
                     round(means[int(0.975 * n_boot)], 4)],
            "share_positive": round(sum(m > 0 for m in means) / len(means), 3)}


def aggregate(scope: str = "core") -> int:
    # E12's summary is deliberately restricted to its own four arms plus the
    # untrained fstseg reference. E13/E14 arms are compared against their matched
    # baselines in `next_steps_summary.py`; mixing them here would pair 2,000-step
    # arms against the 4,000-step standard and invite a wrong reading.
    core = {"standard", "barrier", "fstbarrier", "morphvocab", "fstseg"}
    arms: dict[str, list[dict]] = collections.defaultdict(list)
    for f in sorted(RESULTS.glob("bench_*.json")):
        if f.name == "bench_summary.json":
            continue
        blob = json.loads(f.read_text())
        if scope == "core" and blob["arm"] not in core:
            continue
        arms[blob["arm"]].append(blob)

    out = {"scope": scope, "arms": {}, "paired_vs_standard": {}, "by_boundaries": {},
           "config": {
        "benchmark": "results/unseen_form_benchmark.jsonl",
        "contexts": "results/context_pool.json.gz",
        "metric": "bits per character of the substituted word, in-context",
        "primary": "bpc_target (lower is better)",
        "control": "the original seen training word in the same slot, same prefix",
    }}
    std_by_seed = {b["seed"]: b for b in arms.get("standard", [])}
    for arm, blobs in arms.items():
        tgt = [b["bpc_target"] for b in blobs]
        ctl = [b["bpc_control"] for b in blobs]
        pen = [b["unseen_penalty"] for b in blobs]
        out["arms"][arm] = {
            "seeds": sorted(b["seed"] for b in blobs),
            "bpc_target": tgt, "bpc_target_mean": round(sum(tgt) / len(tgt), 4),
            "bpc_control": ctl, "bpc_control_mean": round(sum(ctl) / len(ctl), 4),
            "unseen_penalty_mean": round(sum(pen) / len(pen), 4),
            "bpc_bare": [b["bpc_bare"] for b in blobs],
            "items": blobs[0]["items"],
            "mean_pieces_per_word": round(
                sum(b["mean_pieces_per_benchmark_word"] for b in blobs) / len(blobs), 3),
        }
        if arm != "standard":
            diffs = []
            for b in blobs:
                s = std_by_seed.get(b["seed"])
                if s is None:
                    continue
                slots = [r["slot"] for r in b["rows"]]
                diffs.append({
                    "seed": b["seed"],
                    "target_minus_standard": bootstrap_diff(
                        per_item_bpc(b, "target"), per_item_bpc(s, "target"),
                        groups=slots),
                    "penalty_minus_standard": bootstrap_diff(
                        [x - y for x, y in zip(per_item_bpc(b, "target"),
                                               per_item_bpc(b, "control"))],
                        [x - y for x, y in zip(per_item_bpc(s, "target"),
                                               per_item_bpc(s, "control"))],
                        groups=slots),
                })
            if diffs:
                out["paired_vs_standard"][arm] = diffs

    # Seed-level inference. Items share a model, so an item-level interval answers
    # "is this item set large enough to measure this pair of checkpoints", not
    # "does the tokenizer help". The dominant variance is the seed; report it.
    seed_diffs = {}
    for arm, blobs in arms.items():
        if arm == "standard":
            continue
        d = []
        for b in blobs:
            s = std_by_seed.get(b["seed"])
            if s is not None:
                d.append(b["bpc_target"] - s["bpc_target"])
        if len(d) >= 2:
            m = sum(d) / len(d)
            sd = (sum((x - m) ** 2 for x in d) / (len(d) - 1)) ** 0.5
            seed_diffs[arm] = {
                "per_seed_bpc_target_minus_standard": [round(x, 4) for x in d],
                "mean": round(m, 4), "sd": round(sd, 4), "n": len(d),
                "t": round(m / (sd / len(d) ** 0.5), 2) if sd else None,
            }
    std_vals = [b["bpc_target"] for b in arms.get("standard", [])]
    std_mean = sum(std_vals) / max(1, len(std_vals))
    out["across_seed"] = {
        "differences": seed_diffs,
        "standard_seed_sd": round(
            (sum((x - std_mean) ** 2 for x in std_vals) / max(1, len(std_vals) - 1)) ** 0.5, 4)
        if len(std_vals) > 1 else None,
        "note": "paired by seed against standard on bpc_target. With three seeds, only "
                "differences of roughly 0.15 bits/char or more are distinguishable at "
                "conventional levels; item-level bootstrap intervals are not tests of "
                "the tokenizer effect because every item in a seed shares one model.",
    }

    buckets: dict[str, dict[int, list]] = collections.defaultdict(
        lambda: collections.defaultdict(list))
    for arm, blobs in arms.items():
        for b in blobs:
            for r in b["rows"]:
                buckets[arm][r["n_bounds"]].append(
                    r["nll_target"] / r["chars_target"] / math.log(2))
    for arm, per in buckets.items():
        out["by_boundaries"][arm] = {
            str(k): {"n": len(v), "bpc": round(sum(v) / len(v), 4)}
            for k, v in sorted(per.items())}

    (RESULTS / "bench_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--all-arms", action="store_true",
                    help="aggregate every arm, not just the E12 core four")
    args = ap.parse_args()
    if args.aggregate:
        return aggregate("all" if args.all_arms else "core")
    if not args.arm:
        ap.error("--arm or --aggregate required")
    run(args.arm, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
