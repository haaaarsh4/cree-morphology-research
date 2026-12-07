"""E22c: tokenizer swap on a pretrained model, without retraining from scratch.

E22 built its repair vocabularies and trained them from step 0.  The regime in
which compositional reuse has the best chance is different: a model that has
already learned to compose under one tokenizer, then meets a new one, so that only
the units change and the model's existing competence is not thrown away.

This module takes the released 4,000-step standard-BPE checkpoint, transplants its
weights into the hybrid inventory, and fine-tunes for 500 steps with the same
optimiser settings as every other arm.

Transplant rule:

* a piece present in both vocabularies keeps its embedding exactly;
* a piece new to the hybrid starts at the **mean of the old embeddings of the old
  pieces it segments into**, so the vector begins where its parts already live;
* the four special tokens are copied;
* every non-embedding parameter -- blocks, layer norms, position embeddings -- is
  copied exactly;
* the optimiser state is **discarded** (fresh AdamW), which is the one deliberate
  discontinuity.

The control is the identical procedure with the standard inventory: 500 more steps
of ordinary training.  So the contrast isolates the swap, not the extra compute.

    python cree_morphology/experiments/reuse/reuse_swap.py --build     # merges files + transplanted checkpoints
    bash scripts/run_reuse_swap.sh         # 500-step continuations, bench, held-out
    python cree_morphology/experiments/reuse/reuse_swap.py --summary    # bucket deltas vs the control
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
GOLD = ROOT / "data" / "gold"
sys.path.insert(0, str(ROOT))

SWAP_HYBRID = "swap_hybrid1024_4k"
SWAP_STD = "swap_standard1024_4k"
SOURCE = "standard1024_4k"
HYBRID = "morphhybrid1024_4k"
FINE_TUNE_STEPS = 500


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def seeds_available(arm: str, prefix: str = "model") -> list[int]:
    out = []
    for p in RESULTS.glob(f"{prefix}_{arm}_s*.pt"):
        try:
            out.append(int(p.stem.rsplit("_s", 1)[1]))
        except ValueError:
            continue
    return sorted(out)


def write_merges(name: str, source_merges: dict, note: str) -> None:
    payload = dict(source_merges)
    payload["source"] = note
    payload["requested"] = len(source_merges["merges"])
    (RESULTS / f"merges_{name}.json").write_text(json.dumps(payload))


def build() -> int:
    import torch

    import cree_morphology.language_model.cree_lm_experiment as LM

    torch.set_num_threads(min(16, torch.get_num_threads()))
    train_sents, _ = LM.splits()

    std = load(RESULTS / f"merges_{SOURCE}.json")
    hyb = load(RESULTS / f"merges_{HYBRID}.json")
    write_merges(SWAP_STD, std, "standard1024_4k inventory, copied for the E22c "
                                 "tokenizer-swap control (500 continuation steps)")
    write_merges(SWAP_HYBRID, hyb, "morphhybrid1024_4k inventory, copied for the "
                                   "E22c tokenizer swap (500 continuation steps)")

    std_merges = [tuple(p) for p in std["merges"]]
    hyb_merges = [tuple(p) for p in hyb["merges"]]
    std_index = LM.build_vocab(std_merges, train_sents)
    hyb_index = LM.build_vocab(hyb_merges, train_sents)
    std_enc = LM.encoder_from(std_merges, active=LM.active_from(std))
    std_rev = {i: t for t, i in std_index.items()}

    if len(std_index) != len(hyb_index):
        raise SystemExit(f"vocab sizes differ: {len(std_index)} vs {len(hyb_index)}; "
                         "the transplant assumes the same embedding shape")

    seeds = seeds_available(SOURCE)
    if not seeds:
        raise SystemExit("no standard1024_4k checkpoints to transplant")
    LM.D_MODEL = 188
    report = {"source": SOURCE, "target": SWAP_HYBRID, "steps": FINE_TUNE_STEPS,
              "vocab": len(hyb_index), "seeds": {}}

    for seed in seeds:
        src = RESULTS / f"model_{SOURCE}_s{seed}.pt"
        state = torch.load(src, map_location="cpu", weights_only=False)
        old = state["model"]
        old_tok = old["tok.weight"]
        emb = torch.empty(len(hyb_index), old_tok.shape[1])
        copied = composed = 0
        for piece, idx in hyb_index.items():
            if piece in std_index:
                emb[idx] = old_tok[std_index[piece]]
                copied += 1
                continue
            parts = std_enc(piece)
            ids = [std_index[p] for p in parts if p in std_index]
            emb[idx] = old_tok[ids].mean(dim=0) if ids else old_tok.mean(dim=0)
            composed += 1

        new_state = {k: v.clone() for k, v in old.items()}
        new_state["tok.weight"] = emb
        new_state["head.weight"] = emb
        model = LM.TinyLM(len(hyb_index))
        missing = model.load_state_dict(new_state, strict=True)  # raises on mismatch
        opt = torch.optim.AdamW(model.parameters(), lr=LM.LR, weight_decay=0.01)
        dst = RESULTS / f"model_{SWAP_HYBRID}_s{seed}.pt"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "step": int(state.get("step", 4000)), "arm": SWAP_HYBRID,
                    "seed": seed, "d_model": 188,
                    "swap_from": str(src.name)}, dst)

        # The control continues from the identical weights with its own inventory.
        ctrl = RESULTS / f"model_{SWAP_STD}_s{seed}.pt"
        ctrl.write_bytes(src.read_bytes())
        report["seeds"][seed] = {"copied_pieces": copied, "composed_pieces": composed,
                                 "missing_keys": list(missing.missing_keys),
                                 "unexpected_keys": list(missing.unexpected_keys)}
        print(f"seed {seed}: {copied} copied, {composed} composed -> {dst.name}",
              flush=True)

    (RESULTS / "reuse_swap_build.json").write_text(json.dumps(report, indent=2))
    return 0


def summary() -> int:
    """Bucket deltas of the swapped model against its own continuation control."""
    import math

    from cree_morphology.experiments.reuse.reuse_repair import bucket_of, morph_counts
    from cree_morphology.analysis.three_questions import item_bpc, LN2  # noqa: F401  (units documented)

    rows = [json.loads(l) for l in
            (GOLD / "gold_heldout_benchmark.jsonl").read_text(
                encoding="utf-8").splitlines() if l.strip()]
    M = {m for m, _ in morph_counts()}
    bmap = {r["word"]: bucket_of(r, M) for r in rows}
    buckets = sorted(set(bmap.values()))

    def seeds_of(arm: str) -> list[int]:
        return sorted({int(p.stem.rsplit("_s", 1)[1])
                       for p in RESULTS.glob(f"bench_{arm}_s*.json")})

    arms = {"swap_control": SWAP_STD, "swap_hybrid": SWAP_HYBRID,
            "pretrained": SOURCE}
    cells: dict[str, dict[int, dict[str, tuple[float, float]]]] = {}
    for name, arm in arms.items():
        cells[name] = {}
        for s in seeds_of(arm):
            sums: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
            for word, nll, chars in item_bpc(RESULTS / f"bench_{arm}_s{s}.json"):
                sums[bmap[word]][0] += nll
                sums[bmap[word]][1] += chars
            cells[name][s] = {b: (v[0], v[1]) for b, v in sums.items()}

    def bpc(cell):
        return cell[0] / max(1e-9, cell[1])

    def total(seed: int, name: str) -> float:
        nll = sum(cells[name][seed][b][0] for b in buckets)
        chars = sum(cells[name][seed][b][1] for b in buckets)
        return nll / max(1e-9, chars)

    common = sorted(set(cells["swap_hybrid"]) & set(cells["swap_control"]))
    if not common:
        raise SystemExit("run scripts/run_reuse_swap.sh first")
    out: dict = {"n_seeds": len(common), "seeds": common,
                 "fine_tune_steps": FINE_TUNE_STEPS,
                 "buckets": dict(collections.Counter(bmap.values())), "arms": {},
                 "deltas": {}}
    for name in arms:
        out["arms"][name] = {
            b: round(sum(bpc(cells[name][s][b]) for s in common) / len(common), 4)
            for b in buckets}
        out["arms"][name]["_total"] = round(
            sum(total(s, name) for s in common) / len(common), 4)

    weights = {}
    for b in buckets:
        w = [cells["swap_control"][s][b][1] for s in common]
        tot = [sum(cells["swap_control"][s][x][1] for x in buckets) for s in common]
        weights[b] = sum(a / t for a, t in zip(w, tot)) / len(common)

    for name in ("swap_hybrid", "pretrained"):
        d = {}
        for b in buckets:
            vals = [bpc(cells[name][s][b]) - bpc(cells["swap_control"][s][b])
                    for s in common]
            mean = sum(vals) / len(vals)
            sd = (sum((x - mean) ** 2 for x in vals) / max(1, len(vals) - 1)) ** 0.5
            t = mean / (sd / math.sqrt(len(vals))) if sd else None
            d[b] = {"mean_delta": round(mean, 4), "t": round(t, 2) if t else None,
                    "contribution": round(weights[b] * mean, 4)}
        tv = [total(s, name) - total(s, "swap_control") for s in common]
        tm = sum(tv) / len(tv)
        tsd = (sum((x - tm) ** 2 for x in tv) / max(1, len(tv) - 1)) ** 0.5
        out["deltas"][name] = {
            "by_bucket": d,
            "weighted_total": round(sum(d[b]["contribution"] for b in d), 4),
            "total_mean": round(tm, 4),
            "total_t": round(tm / (tsd / math.sqrt(len(tv))), 2) if tsd else None,
            "n": len(tv),
        }

    (RESULTS / "reuse_swap.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: {"total": v["weighted_total"], "t": v["total_t"],
                          "suffix_only": v["by_bucket"]["suffix_only"]}
                      for k, v in out["deltas"].items()}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.build:
        return build()
    if args.summary:
        return summary()
    ap.error("--build or --summary required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
