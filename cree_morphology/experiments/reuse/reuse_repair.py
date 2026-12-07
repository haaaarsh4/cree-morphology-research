"""E22: the repair experiment. Can the reuse failure be fixed?

E21 showed the dictionary vocabulary is best where nothing new must be composed
and worst where a known ending must attach to an unseen stem.  That is a
*mechanism* claim, and it implies two specific defects, each of which can be
repaired without touching the model:

1. **Character fallback on a new stem.**  The morph vocabulary can only emit
   morph surfaces and single characters.  When a stem is unseen, every one of
   its characters becomes a token, which makes `suffix_only` items long and
   locally unpredictable.  Repair: a *hybrid* vocabulary that keeps morph pieces
   for known material and the standard BPE merges as a fallback, so a new stem
   costs subword pieces instead of characters.
2. **Canonical/allomorph mismatch (F19).**  The vocabulary holds one surface per
   morpheme, but the benchmark contains the other surfaces of the same morpheme
   (`-ak` vs `-wak`).  Repair: add the attested *surface variants* of the
   frequent morphs, keeping the canonical forms so boundary alignment is not
   traded away.

Both vocabularies are built at the same piece budget (1024) and padded to the
standard arm's exact piece count, so the model's parameter count is identical
and only the encoder differs.

This module has three modes:

    python cree_morphology/experiments/reuse/reuse_repair.py --build       # write the four vocabulary files
    python cree_morphology/experiments/reuse/reuse_repair.py --intrinsic   # mechanism test, before any training
    python cree_morphology/experiments/reuse/reuse_repair.py --summary     # bucket deltas after training

The intrinsic mode is the pre-registered gate: it reports, per bucket, how often
the final morph is an emittable piece and what share of an unseen stem's
characters can be covered by multi-character pieces.  If the vocabulary does not
move those numbers, the hypothesis is wrong and training it would only add noise.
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

from cree_morphology.tokenization.allomorph_vocab import edit_distance  # noqa: E402
from cree_morphology.tokenization.build_morph_vocab import score, strip  # noqa: E402
from cree_morphology.common.fst_index import CHARS, RESULTS as FST_RESULTS  # noqa: E402

BUDGET = 1024
MORPH_SHARE = 620          # morph pieces in the hybrid arm
VARIANT_CANONICAL = 512    # canonical morphs that get surface variants

HYBRID = ("morphhybrid1024", "morphhybrid1024_4k")
ALLO = ("morphallo1024", "morphallo1024_4k")
NEW_ARMS = HYBRID + ALLO


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def morph_counts() -> list[tuple[str, int]]:
    rows = load(RESULTS / "train_morph_counts.json")
    return [(r["morph"], int(r["count"])) for r in rows]


def merged_pieces(path: Path) -> list[str]:
    """In merge order, the string each merge produces (BPE ranks preserved)."""
    return [a + b for a, b in load(path)["merges"]]


def as_merges(pieces: list[str]) -> list[list[str]]:
    return [[p[:-1], p[-1]] for p in pieces if len(p) > 1]


def write_arm(arm: str, pieces: list[str], target_pieces: int,
              filler: list[str], note: str) -> dict:
    """Write a vocabulary padded to `target_pieces` distinct pieces.

    `active` is the intended inventory; padding merges exist only to occupy the
    parameter slots the standard arm also pays for (the induced_fert mechanism).
    """
    pieces = list(dict.fromkeys(p for p in pieces if len(p) > 1))
    active = set(pieces)
    merges = as_merges(pieces)
    seen = {a + b for a, b in merges}
    # `target_pieces` counts the alphabet too, and the alphabet is always present.
    target_merges = max(0, target_pieces - len(CHARS))
    for f in filler:
        if len(seen) >= target_merges:
            break
        if len(f) < 2 or f in seen:
            continue
        merges.append([f[:-1], f[-1]])
        seen.add(f)
    payload = {
        "merges": merges,
        "active": sorted(active),
        "requested": BUDGET,
        "realised": len(active),
        "vocab_pieces": len(seen | CHARS),
        "d_model": 188,
        "source": note,
    }
    (RESULTS / f"merges_{arm}.json").write_text(json.dumps(payload))
    return payload


def build() -> int:
    counts = morph_counts()
    ranked = [(m, c) for m, c in counts if len(m) > 1 and m.strip()]
    ranked.sort(key=lambda mc: -mc[1])
    std_pieces = merged_pieces(RESULTS / "merges_standard1024.json")
    std_distinct = len(set(std_pieces) | set(CHARS))
    print(f"standard1024: {len(std_pieces)} merges, {std_distinct} distinct pieces")

    # 1. Hybrid: frequent morphs + standard BPE pieces as the fallback.
    morph_part = [m for m, _ in ranked[:MORPH_SHARE]]
    bpe_part = [p for p in std_pieces if p not in set(morph_part)]
    hybrid = morph_part + bpe_part[:BUDGET - len(morph_part)]
    write_arm(HYBRID[0], hybrid, std_distinct, std_pieces,
              "morph surfaces (620) plus standard BPE merges as a fallback for "
              "unseen stems: the E22 hybrid repair")
    payload = load(RESULTS / f"merges_{HYBRID[0]}.json")
    (RESULTS / f"merges_{HYBRID[1]}.json").write_text(json.dumps(payload))
    print("hybrid:", payload["realised"], "active,", payload["vocab_pieces"], "pieces")

    # 2. Allomorphs: canonical forms first, then their attested surface variants.
    canonical = [m for m, _ in ranked[:VARIANT_CANONICAL]]
    by_last = collections.defaultdict(list)
    for m, c in ranked:
        by_last[m[-1]].append((m, c))
    allo = list(canonical)
    need = BUDGET - len(allo)
    for canon in canonical:
        if need <= 0:
            break
        for cand, _ in by_last[canon[-1]]:
            if need <= 0:
                break
            if cand in allo or abs(len(cand) - len(canon)) > 2:
                continue
            if edit_distance(cand, canon, 2) <= 2:
                allo.append(cand)
                need -= 1
    write_arm(ALLO[0], allo, std_distinct, std_pieces,
              "the 512 most frequent FST morph surfaces plus attested surface "
              "variants of the same morph class: the E22 allomorph repair")
    payload = load(RESULTS / f"merges_{ALLO[0]}.json")
    (RESULTS / f"merges_{ALLO[1]}.json").write_text(json.dumps(payload))
    print("allomorph:", payload["realised"], "active,", payload["vocab_pieces"], "pieces")
    return 0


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


def intrinsic() -> int:
    import cree_morphology.language_model.cree_lm_experiment as LM

    bench = [json.loads(l) for l in
             (FST_RESULTS / "unseen_form_benchmark.jsonl").read_text(
                 encoding="utf-8").splitlines() if l.strip()]
    gold = {b["word"]: {"segmented": b["segmented"]} for b in bench}
    rows = [json.loads(l) for l in
            (GOLD / "gold_heldout_benchmark.jsonl").read_text(
                encoding="utf-8").splitlines() if l.strip()]
    M = {m for m, _ in morph_counts()}
    buckets = collections.Counter(bucket_of(r, M) for r in rows)
    morphs = [m for b in bench for m in b["segmented"].split("|") if m]

    arms = ["standard1024", "morphvocab1024", "induced_fert"] + list(NEW_ARMS)
    out: dict = {"buckets": dict(buckets), "arms": {}}
    for arm in arms:
        payload = load(RESULTS / f"merges_{arm}.json")
        merges = [tuple(p) for p in payload["merges"]]
        active = LM.active_from(payload)
        enc = LM.encoder_from(merges, active=active,
                              dropout=payload.get("dropout", 0.0))
        pieces = set(enc._active)
        LM.D_MODEL = 188
        params = sum(p.numel() for p in LM.TinyLM(len(LM.build_vocab(merges, LM.splits()[0]))).parameters())
        rec = strip(score([(b["word"], 1) for b in bench], gold, pieces))
        rec.update({
            "vocab_pieces": len(enc.pieces),
            "parameters": params,
            "morph_coverage": round(
                sum(m in pieces or len(m) == 1 for m in morphs) / len(morphs), 4),
            "bench_fertility": round(
                sum(len(enc(b["word"])) for b in bench) / len(bench), 3),
        })

        # Per-bucket mechanism: is the known ending emittable, and how much of an
        # unseen stem can the encoder cover with pieces longer than one character?
        per: dict[str, dict] = {}
        for b in buckets:
            items = [r for r in rows if bucket_of(r, M) == b]
            if not items:
                continue
            suffix_piece = []
            stem_nonchar = []
            word_nonchar = []
            for r in items:
                toks = enc(r["word"])
                covered = sum(len(t) for t in toks if len(t) > 1)
                word_nonchar.append(covered / max(1, len(r["word"])))
                if r["n_morph_boundaries"] == 0:
                    continue
                suffix_piece.append(1.0 if r["morphs"][-1] in pieces else 0.0)
                stem_chars = sum(len(m) for m in r["morphs"][:-1])
                stem_cov = sum(len(t) for t in toks if len(t) > 1)
                stem_cov = min(stem_cov, stem_chars) if stem_chars else 0.0
                stem_nonchar.append(stem_cov / stem_chars if stem_chars else 1.0)
            per[b] = {
                "items": len(items),
                "suffix_is_piece": round(sum(suffix_piece) / len(suffix_piece), 4)
                if suffix_piece else None,
                "stem_chars_in_multi_char_pieces": round(
                    sum(stem_nonchar) / len(stem_nonchar), 4) if stem_nonchar else None,
                "word_chars_in_multi_char_pieces": round(
                    sum(word_nonchar) / len(word_nonchar), 4),
            }
        rec["by_bucket"] = per
        out["arms"][arm] = rec
        print(f"{arm:18s} pieces {len(enc.pieces):5d} params {params} "
              f"F1 {rec['f1']:.3f} suffix-piece "
              f"{per['suffix_only']['suffix_is_piece']:.3f} stem-nonchar "
              f"{per['suffix_only']['stem_chars_in_multi_char_pieces']:.3f}", flush=True)

    (RESULTS / "reuse_repair_intrinsic.json").write_text(json.dumps(out, indent=2))
    return 0


def summary() -> int:
    """Bucket deltas for the repair arms, char-weighted exactly as in E21."""
    from cree_morphology.analysis.three_questions import item_bpc

    rows = [json.loads(l) for l in
            (GOLD / "gold_heldout_benchmark.jsonl").read_text(
                encoding="utf-8").splitlines() if l.strip()]
    M = {m for m, _ in morph_counts()}
    bmap = {r["word"]: bucket_of(r, M) for r in rows}
    steps = {"2000": {"standard": "standard1024"},
             "4000": {"standard": "standard1024_4k"}}
    steps["2000"].update({"morphvocab": "morphvocab1024",
                          "morphhybrid": "morphhybrid1024",
                          "morphallo": "morphallo1024"})
    steps["4000"].update({"morphvocab": "morphvocab1024_4k",
                          "morphhybrid": "morphhybrid1024_4k",
                          "morphallo": "morphallo1024_4k"})
    buckets = sorted(set(bmap.values()))

    def seeds_of(arm: str) -> list[int]:
        return sorted({int(p.stem.rsplit("_s", 1)[1])
                       for p in FST_RESULTS.glob(f"bench_{arm}_s*.json")})

    out: dict = {"buckets": dict(collections.Counter(bmap.values())),
                 "steps": {}, "seeds": {}}
    for label, arms in steps.items():
        cells: dict[str, dict[int, dict[str, tuple[float, float]]]] = {}
        for name, arm in arms.items():
            cells[name] = {}
            for s in seeds_of(arm):
                sums: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
                for word, nll, chars in item_bpc(FST_RESULTS / f"bench_{arm}_s{s}.json"):
                    sums[bmap[word]][0] += nll
                    sums[bmap[word]][1] += chars
                cells[name][s] = {b: (v[0], v[1]) for b, v in sums.items()}
            out["seeds"].setdefault(label, {})[name] = sorted(cells[name])

        def bpc(cell):
            return cell[0] / max(1e-9, cell[1])

        block: dict = {"arms": {}, "deltas": {}, "heldout": {}}
        for name in arms:
            ss = sorted(cells[name])
            block["arms"][name] = {
                b: round(sum(bpc(cells[name][s][b]) for s in ss) / len(ss), 4)
                for b in buckets if all(b in cells[name][s] for s in ss)}
            block["arms"][name]["_total"] = round(sum(
                sum(cells[name][s][b][0] for b in buckets)
                / max(1e-9, sum(cells[name][s][b][1] for b in buckets))
                for s in ss) / len(ss), 4)
            block["arms"][name]["_n"] = len(ss)

        for name in arms:
            if name == "standard":
                continue
            common = sorted(set(cells[name]) & set(cells["standard"]))
            if not common:
                continue
            n = len(common)
            weights = {}
            for b in buckets:
                w = [cells["standard"][s][b][1] for s in common]
                tot = [sum(cells["standard"][s][x][1] for x in buckets) for s in common]
                weights[b] = sum(a / t for a, t in zip(w, tot)) / n

            def total(seed: int, nm: str) -> float:
                nll = sum(cells[nm][seed][b][0] for b in buckets)
                chars = sum(cells[nm][seed][b][1] for b in buckets)
                return nll / max(1e-9, chars)

            d = {}
            for b in buckets:
                vals = [bpc(cells[name][s][b]) - bpc(cells["standard"][s][b])
                        for s in common]
                mean = sum(vals) / n
                sd = (sum((x - mean) ** 2 for x in vals) / max(1, n - 1)) ** 0.5
                t = mean / (sd / n ** 0.5) if sd else None
                d[b] = {"mean_delta": round(mean, 4), "t": round(t, 2) if t else None,
                        "contribution": round(weights[b] * mean, 4)}
            # The aggregate delta and its own t, paired by seed like the buckets.
            tv = [total(s, name) - total(s, "standard") for s in common]
            tmean = sum(tv) / n
            tsd = (sum((x - tmean) ** 2 for x in tv) / max(1, n - 1)) ** 0.5
            block["deltas"][name] = {
                "by_bucket": d,
                "weighted_total": round(sum(d[b]["contribution"] for b in d), 4),
                "total_mean": round(tmean, 4),
                "total_t": round(tmean / (tsd / n ** 0.5), 2) if tsd else None,
                "n": n,
                "total_per_seed": [round(total(s, name), 4) for s in common],
                "baseline_total_per_seed": [round(total(s, "standard"), 4)
                                            for s in common],
            }
            # Held-out text, the rule's second condition.
            for metric in ("bits_per_char_all", "bits_per_char_unseen"):
                vals = [load(FST_RESULTS / f"eval_{arms[name]}_s{s}.json")[metric]
                        for s in common]
                base = [load(FST_RESULTS / f"eval_{arms['standard']}_s{s}.json")[metric]
                        for s in common]
                dv = [a - b for a, b in zip(vals, base)]
                mean = sum(dv) / n
                sd = (sum((x - mean) ** 2 for x in dv) / max(1, n - 1)) ** 0.5
                block["heldout"].setdefault(name, {})[metric] = {
                    "mean": round(sum(vals) / n, 4),
                    "mean_delta": round(mean, 4),
                    "t": round(mean / (sd / n ** 0.5), 2) if sd else None,
                }
        out["steps"][label] = block
        print(f"\n== {label} steps ==")
        for name, v in block["deltas"].items():
            h = block["heldout"][name]
            print(f"{name:14s} bpc {block['arms'][name]['_total']:.4f} "
                  f"total {v['weighted_total']:+.4f} (t {v['total_t']}, n {v['n']})  "
                  + "  ".join(
                      f"{b} {v['by_bucket'][b]['mean_delta']:+.3f} "
                      f"(t {v['by_bucket'][b]['t']})"
                      for b in ("both_known", "suffix_only"))
                  + f"  heldout all {h['bits_per_char_all']['mean_delta']:+.4f}"
                    f" ({h['bits_per_char_all']['t']})"
                    f" unseen {h['bits_per_char_unseen']['mean_delta']:+.4f}")
    (RESULTS / "reuse_repair.json").write_text(json.dumps(out, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--intrinsic", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.build:
        return build()
    if args.intrinsic:
        return intrinsic()
    if args.summary:
        return summary()
    ap.error("--build, --intrinsic or --summary required")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
