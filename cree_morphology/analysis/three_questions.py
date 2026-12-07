"""E21: the three questions, answered from existing artefacts.

The commissioned question separates into discovery, reuse and benefit. Discovery
and benefit had direct evidence (E16-E20). Reuse had only an aggregate benchmark
BPC, which pools items requiring composition with items whose parts were all seen.
This module adds the missing grain without training anything; it reads
`results/bench_*.json`, `results/merges_*.json` and the released gold.

Unit identity: boundary F1 says whether the split points are right, not whether
the pieces are morphemes. For each vocabulary it reports the share of non-character
pieces that are attested morph surfaces, and the share of morph tokens they cover.

Composition buckets, assigned from gold morphology and training attestation:

    monomorphemic   no boundary
    both_known      every morph attested in training
    suffix_only     final morph attested, at least one stem morph unseen
    stem_only       final morph unseen, some stem morph attested (n=15)

`suffix_only` is the reuse test. Deltas are within bucket, so bucket difficulty
cannot masquerade as a tokenizer effect.

    python cree_morphology/analysis/three_questions.py
"""
from __future__ import annotations

import collections
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
GOLD = ROOT / "data" / "gold"
SEEDS = (0, 1, 2)
LN2 = math.log(2)

ARMS = {
    "2000": {
        "standard": "standard1024",
        "fst_morphvocab": "morphvocab1024",
        "induced_1024": "induced1024",
        "induced_fertility": "induced_fert",
        "rank_cut": "standard1024_fine",
        "merge_dropout": "standard1024_drop",
    },
    "4000": {
        "standard": "standard1024_4k",
        "fst_morphvocab": "morphvocab1024_4k",
        "induced_1024": "induced1024_4k",
        "induced_fertility": "induced_fert_4k",
        "rank_cut": "standard1024_fine_4k",
        "merge_dropout": "standard1024_drop_4k",
    },
}
LABEL = {
    "standard": "standard BPE",
    "fst_morphvocab": "FST morph vocabulary",
    "induced_1024": "induced, 1,024 pieces",
    "induced_fertility": "induced, fertility-matched",
    "rank_cut": "rank cut, 512 merges",
    "merge_dropout": "merge dropout, p 0.10",
}
UNIT_VOCABS = {
    "standard1024": ("merges", "results/merges_standard1024.json"),
    "induced1024": ("merges", "results/merges_induced1024.json"),
    "induced_fert": ("merges", "results/merges_induced_fert.json"),
    "morphvocab1024": ("list", "results/morph_vocab.json"),
}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def train_morphs() -> dict[str, int]:
    return {d["morph"]: d["count"] for d in load("train_morph_counts.json")}


def items() -> list[dict]:
    return [json.loads(l) for l in
            (GOLD / "gold_heldout_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def units(path: str, kind: str, limit: int | None = None) -> set[str]:
    if kind == "list":
        pieces = load(path.split("/", 1)[1])
        if limit:
            pieces = pieces[:limit]
        return {p for p in pieces if len(p) >= 2}
    payload = load(path.split("/", 1)[1])
    merged = {a + b for a, b in payload["merges"]}
    return {u for u in merged if len(u) >= 2}


def unit_audit() -> dict:
    morphs = train_morphs()
    M = set(morphs)
    M2 = {m for m in M if len(m) >= 2}
    total_tokens = sum(morphs[m] for m in M2)

    out: dict = {
        "design": "non-character pieces (length >= 2) compared with the 7,559 attested "
                  "morph surfaces; precision over pieces, recall over morph types and "
                  "over training morph tokens",
        "morph_types_scored": len(M2),
        "morph_tokens_scored": total_tokens,
        "vocabularies": {},
    }
    rng = random.Random(7)
    for name, (kind, path) in UNIT_VOCABS.items():
        U = units(path, kind, limit=1024 if kind == "list" else None)
        hit = U & M2
        prec = len(hit) / max(1, len(U))
        # descriptive interval over pieces, not over corpora
        boots = []
        ul = sorted(U)
        for _ in range(2000):
            sample = [ul[rng.randrange(len(ul))] for _ in ul]
            boots.append(sum(1 for u in sample if u in M2) / len(sample))
        boots.sort()
        covered = sum(morphs[m] for m in hit)
        out["vocabularies"][name] = {
            "pieces": len(U),
            "pieces_that_are_morphs": len(hit),
            "unit_precision": round(prec, 4),
            "unit_precision_ci95": [round(boots[50], 4), round(boots[1950], 4)],
            "morph_type_recall": round(len(hit) / len(M2), 4),
            "morph_token_recall": round(covered / total_tokens, 4),
            "top_units": sorted(hit, key=lambda m: -morphs[m])[:12],
            "note": ("definitional: this vocabulary is the morph list, so precision is "
                     "1.0 by construction and is not evidence"
                     if kind == "list" else
                     "discovered pieces, scored against morphs they never saw"),
        }
    return out


def bucket_of(row: dict, M: set[str]) -> str:
    if row["n_morph_boundaries"] == 0:
        return "monomorphemic"
    ms = row["morphs"]
    suffix_known = ms[-1] in M
    stem_known = [m in M for m in ms[:-1]]
    if suffix_known and all(stem_known):
        return "both_known"
    if suffix_known:
        return "suffix_only"
    if any(stem_known):
        return "stem_only"
    return "neither"


def item_bpc(path: Path) -> list[tuple[str, float, float]]:
    """(word, nll in bits, characters) per item, so bucket BPC stays char-weighted."""
    blob = json.loads(path.read_text())
    return [(r["word"], r["nll_target"] / LN2, r["chars_target"]) for r in blob["rows"]]


def bucket_table() -> dict:
    M = set(train_morphs())
    gold = items()
    bmap = {r["word"]: bucket_of(r, M) for r in gold}
    counts = collections.Counter(bmap.values())

    out: dict = {
        "design": "deltas are within bucket, so bucket difficulty cannot produce them; "
                  "unit of replication is the seed (3), items are descriptive",
        "buckets": {k: {"items": counts[k]} for k in
                    ("monomorphemic", "both_known", "suffix_only", "stem_only", "neither")},
        "steps": {},
    }

    for steps, arms in ARMS.items():
        # Bucket BPCs are pooled over items by characters, exactly like the aggregate
        # metric, so the weighted decomposition below sums to the aggregate delta.
        per_seed: dict[str, dict[str, dict[str, tuple[float, float]]]] = {
            s: {} for s in SEEDS}
        for label, arm in arms.items():
            for s in SEEDS:
                sums: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
                for word, nll, chars in item_bpc(RESULTS / f"bench_{arm}_s{s}.json"):
                    sums[bmap[word]][0] += nll
                    sums[bmap[word]][1] += chars
                per_seed[s][label] = {b: (v[0], v[1]) for b, v in sums.items()}

        def bpc_of(cell: tuple[float, float]) -> float:
            return cell[0] / max(1e-9, cell[1])

        block: dict = {"arms": {}, "deltas": {}}
        for label in arms:
            block["arms"][label] = {
                b: round(sum(bpc_of(per_seed[s][label][b]) for s in SEEDS) / len(SEEDS), 4)
                for b in counts
            }
        for label in arms:
            if label == "standard":
                continue
            d: dict = {}
            for b in counts:
                vals = [bpc_of(per_seed[s][label][b]) - bpc_of(per_seed[s]["standard"][b])
                        for s in SEEDS]
                n = len(vals)
                mean = sum(vals) / n
                sd = (sum((x - mean) ** 2 for x in vals) / (n - 1)) ** 0.5
                t = mean / (sd / math.sqrt(n)) if sd else None
                d[b] = {
                    "mean_delta": round(mean, 4),
                    "sd": round(sd, 4),
                    "t": round(t, 2) if t is not None else None,
                    "mde_at_t4": round(4 * sd / math.sqrt(n), 4),
                    "per_seed": [round(x, 4) for x in vals],
                }
            # Character weight of each bucket, averaged over seeds; contributions are
            # EXACT shares of the aggregate delta, not item-count shares.
            weights = {}
            for b in counts:
                w = [per_seed[s]["standard"][b][1] for s in SEEDS]
                tot = [sum(per_seed[s]["standard"][x][1] for x in counts) for s in SEEDS]
                weights[b] = sum(wv / tv for wv, tv in zip(w, tot)) / len(SEEDS)
            block["deltas"][label] = {
                "by_bucket": d,
                "char_weight": {b: round(weights[b], 4) for b in counts},
                "weighted_total": round(sum(weights[b] * d[b]["mean_delta"]
                                            for b in counts), 4),
                "bucket_contribution": {b: round(weights[b] * d[b]["mean_delta"], 4)
                                        for b in counts},
            }
        out["steps"][steps] = block
    return out


def bucket_null(reps: int = 5000, seed: int = 101) -> dict:
    """Is the concentration on `both_known` / `suffix_only` more than chance?

    The headline shares (63% of the 2,000-step gain on all-morphs-known items, 56%
    of the 4,000-step loss on the composition bucket) are point estimates.  They
    could arise from *any* set of items of the same size, because per-item deltas are
    not uniform.  This null asks the right question: draw a random subset of items
    with the same item count, recompute the same char-weighted contribution
    estimator, and count how often a random subset carries as much of the aggregate
    effect as the morphologically defined bucket does.

    The denominator is the arm's own observed weighted total, a property of the arm
    and not of the bucket partition, so the share stays defined even when a permuted
    subset has the opposite sign.
    """
    import numpy as np

    M = set(train_morphs())
    gold = items()
    bmap = {r["word"]: bucket_of(r, M) for r in gold}
    words = [r["word"] for r in gold]
    idx = {w: i for i, w in enumerate(words)}
    out: dict = {
        "design": "random subsets of the same item count, holding each item's delta "
                  "and the standard arm's character count fixed; estimator identical "
                  "to the decomposition; denominator is the observed total, so a "
                  "permuted subset with the opposite sign is reported, not clipped",
        "reps": reps,
        "steps": {},
    }
    rng = np.random.default_rng(seed)

    for steps, arms in ARMS.items():
        base = {}
        for s in SEEDS:
            rows = item_bpc(RESULTS / f"bench_{arms['standard']}_s{s}.json")
            base[s] = (np.array([nll for _, nll, _ in rows]),
                       np.array([ch for _, _, ch in rows]))
        block: dict = {}
        for label, arm in arms.items():
            if label == "standard":
                continue
            arm_bits, arm_chars = {}, {}
            for s in SEEDS:
                rows = item_bpc(RESULTS / f"bench_{arm}_s{s}.json")
                arm_bits[s] = np.array([nll for _, nll, _ in rows])
                arm_chars[s] = np.array([ch for _, _, ch in rows])
            totals = {s: base[s][1].sum() for s in SEEDS}

            def contribution(mask, s):
                c, cb = arm_chars[s][mask].sum(), base[s][1][mask].sum()
                if c <= 0 or cb <= 0:
                    return 0.0
                return (cb / totals[s]) * (arm_bits[s][mask].sum() / c
                                           - base[s][0][mask].sum() / cb)

            observed = {}
            for b in set(bmap.values()):
                mask = np.array([bmap[w] == b for w in words])
                observed[b] = sum(contribution(mask, s) for s in SEEDS) / len(SEEDS)
            total = sum(observed.values())
            if not total:
                continue
            block[label] = {"observed_contribution": {b: round(v, 4)
                                                       for b, v in observed.items()},
                            "observed_total": round(total, 4),
                            "buckets": {}}
            for target in ("both_known", "suffix_only"):
                size = sum(1 for w in words if bmap[w] == target)
                if not size:
                    continue
                obs_share = observed[target] / total
                null = np.empty(reps)
                for r in range(reps):
                    mask = np.zeros(len(words), dtype=bool)
                    mask[rng.choice(len(words), size=size, replace=False)] = True
                    null[r] = sum(contribution(mask, s) for s in SEEDS) / len(SEEDS) / total
                ge = int((null >= obs_share).sum())
                block[label]["buckets"][target] = {
                    "items": size,
                    "char_weight": round(float(base[SEEDS[0]][1][
                        np.array([bmap[w] == target for w in words])].sum()
                        / totals[SEEDS[0]]), 4),
                    "observed_share": round(obs_share, 4),
                    "null_mean": round(float(null.mean()), 4),
                    "null_sd": round(float(null.std()), 4),
                    "null_ci95": [round(float(np.quantile(null, 0.025)), 4),
                                  round(float(np.quantile(null, 0.975)), 4)],
                    "permutation_p": round((1 + ge) / (reps + 1), 4),
                    "note": "one-sided: how often a random subset of the same size "
                            "carries at least this share of the observed effect",
                }
        out["steps"][steps] = block
    return out


def main() -> int:
    out = {
        "generated_by": "cree_morphology/analysis/three_questions.py",
        "question": "A discover, B reuse, C benefit",
        "status": "exploratory analysis of released artefacts, not a pre-registered test; "
                  "the pre-registered rule applies to the E19/E20 arms and is reported "
                  "elsewhere",
        "unit_identity": unit_audit(),
        "composition": bucket_table(),
        "bucket_null": bucket_null(),
    }
    (RESULTS / "three_questions.json").write_text(json.dumps(out, indent=2))

    u = out["unit_identity"]["vocabularies"]
    print("== A. unit identity ==")
    for k, v in u.items():
        print(f"{k:16s} pieces {v['pieces']:5d}  unit-precision {v['unit_precision']:.3f} "
              f"  morph-token recall {v['morph_token_recall']:.3f}")
    print("\n== B/C. composition ==")
    print("buckets:", {k: v["items"] for k, v in out["composition"]["buckets"].items()})
    for steps in ("2000", "4000"):
        print(f"-- {steps} steps --")
        for label in ARMS[steps]:
            if label == "standard":
                continue
            d = out["composition"]["steps"][steps]["deltas"][label]
            cells = "  ".join(f"{b}:{d['by_bucket'][b]['mean_delta']:+.3f}"
                              f"(t {d['by_bucket'][b]['t']})" for b in
                              ("both_known", "suffix_only"))
            print(f"{label:20s} {cells}  weighted {d['weighted_total']:+.3f}")
    print("\n== E24. permutation null for the headline shares ==")
    for steps, arms in out["bucket_null"]["steps"].items():
        for label, block in arms.items():
            for b, v in block["buckets"].items():
                print(f"{steps} {label:16s} {b:11s} share {v['observed_share']:+.3f} "
                      f"(null {v['null_mean']:+.3f} "
                      f"[{v['null_ci95'][0]:+.3f},{v['null_ci95'][1]:+.3f}], "
                      f"p {v['permutation_p']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
