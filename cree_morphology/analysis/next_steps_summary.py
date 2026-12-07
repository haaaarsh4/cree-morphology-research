"""Aggregate E13-E15 into one evidence file under the pre-registered rule.

An arm succeeds only if all three conditions hold:

  1. mean BPC of the in-context unseen form is lower than its matched baseline;
  2. the seed-paired |t| is at least 4;
  3. held-out text BPC degrades by at most 0.05 bits/char overall and 0.10 on
     unseen tokens.

With three seeds, |t| = 4 is the smallest defensible bar and corresponds to a
minimum detectable effect of about 4*sd/sqrt(3). A null result stays a null.

    python cree_morphology/analysis/next_steps_summary.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
SEEDS = (0, 1, 2)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def paired(arm: str, baseline: str) -> dict:
    diffs, held_all, held_unseen = [], [], []
    for seed in SEEDS:
        a = load(RESULTS / f"bench_{arm}_s{seed}.json")
        b = load(RESULTS / f"bench_{baseline}_s{seed}.json")
        diffs.append(a["bpc_target"] - b["bpc_target"])
        ea = load(RESULTS / f"eval_{arm}_s{seed}.json")
        eb = load(RESULTS / f"eval_{baseline}_s{seed}.json")
        held_all.append(ea["bits_per_char_all"] - eb["bits_per_char_all"])
        held_unseen.append(ea["bits_per_char_unseen"] - eb["bits_per_char_unseen"])
    n = len(diffs)
    mean = sum(diffs) / n
    sd = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5
    t = mean / (sd / math.sqrt(n)) if sd else None
    return {
        "baseline": baseline,
        "per_seed_bpc_target_delta": [round(d, 4) for d in diffs],
        "mean_bpc_target_delta": round(mean, 4),
        "sd": round(sd, 4),
        "t": round(t, 2) if t is not None else None,
        "mde_at_t4": round(4 * sd / math.sqrt(n), 4),
        "per_seed_heldout_all_delta": [round(d, 4) for d in held_all],
        "mean_heldout_all_delta": round(sum(held_all) / n, 4),
        "per_seed_heldout_unseen_delta": [round(d, 4) for d in held_unseen],
        "mean_heldout_unseen_delta": round(sum(held_unseen) / n, 4),
    }


def verdict(block: dict) -> dict:
    better = block["mean_bpc_target_delta"] < 0
    strong = block["t"] is not None and abs(block["t"]) >= 4
    safe = (block["mean_heldout_all_delta"] <= 0.05
            and block["mean_heldout_unseen_delta"] <= 0.10)
    return {
        "primary_improves": better,
        "seed_level_t_at_least_4": strong,
        "no_heldout_degradation": safe,
        "passes": bool(better and strong and safe),
    }


def main() -> int:
    out: dict = {
        "generated_by": "cree_morphology/analysis/next_steps_summary.py",
        "seeds": list(SEEDS),
        "unit_of_replication": "seed (models sharing a seed are one replicate)",
        "success_rule": [
            "mean in-context BPC of the unseen form is lower than the matched baseline",
            "seed-paired |t| >= 4",
            "held-out text BPC degrades by <= 0.05 all tokens and <= 0.10 unseen tokens",
        ],
        "budget": {},
        "verified": {},
        "allomorph": {},
    }

    # All budget arms and the 642-token reference are trained for 2,000 steps, so
    # the across-budget comparison is length-matched as well as parameter-matched.
    out["budget"]["standard2k"] = {"vs_642_standard_4000": paired("standard2k", "standard")}
    for n in (1024, 4096):
        for kind in ("standard", "morphvocab"):
            arm = f"{kind}{n}"
            out["budget"][arm] = {
                "vs_matched_standard": paired(arm, f"standard{n}"),
                "vs_642_standard_2k": paired(arm, "standard2k"),
            }
        out["budget"][f"morphvocab{n}"]["verdict_vs_matched"] = verdict(
            out["budget"][f"morphvocab{n}"]["vs_matched_standard"])

    out["verified"]["verified"] = {
        "vs_token_matched_control": paired("verified", "verifiedcontrol"),
        "vs_full_corpus_standard": paired("verified", "standard2k"),
    }

    # E13b: the 1,024-piece pair at the original 4,000-step length. This tests
    # whether the 2,000-step win is a training-budget artefact.
    if (RESULTS / "bench_morphvocab1024_4k_s2.json").exists():
        rep = paired("morphvocab1024_4k", "standard1024_4k")
        out["budget"]["replication_4k_steps"] = {
            "morphvocab1024_4k_vs_standard1024_4k": rep,
            "verdict": verdict(rep),
        }
        # Same tokenizer, four times the steps: does the 2,000-step result survive?
        out["budget"]["replication_4k_steps"]["standard1024_4k_vs_standard1024"] = \
            paired("standard1024_4k", "standard1024")
        out["budget"]["replication_4k_steps"]["morphvocab1024_4k_vs_morphvocab1024"] = \
            paired("morphvocab1024_4k", "morphvocab1024")
    out["verified"]["verified"]["verdict_vs_control"] = verdict(
        out["verified"]["verified"]["vs_token_matched_control"])

    # E15 is intrinsic-only: the trained arms were not run because the vocabulary
    # lost coverage and alignment before any model was involved.
    clusters = load(RESULTS / "allomorph_clusters.json")
    out["allomorph"] = {
        "benchmark_f1": clusters["benchmark"]["f1"],
        "plain_benchmark_f1": clusters["plain_morphvocab_benchmark"]["f1"],
        "delta_f1": clusters["delta_f1"],
        "morph_coverage": clusters["benchmark"]["morph_coverage"],
        "plain_morph_coverage": clusters["plain_morphvocab_benchmark"]["morph_coverage"],
        "delta_coverage": clusters["delta_coverage"],
        "trained": (RESULTS / "bench_morphvocab_allo_s0.json").exists(),
        "verdict": ("rejected at the intrinsic stage: the round-robin vocabulary "
                    "covers fewer benchmark morphs and aligns worse than the "
                    "frequency-ranked 600-piece vocabulary, so no model was trained"),
    }

    # E16-E19: everything that never saw an FST analysis.  The models here are
    # trained on vocabularies induced from raw text, so a win would mean the
    # dictionary is not needed; a null means induction matched the dictionary's
    # alignment but not its downstream benefit.
    out["unsupervised"] = {}
    seg_path = RESULTS / "unsupervised_segmentation.json"
    if seg_path.exists():
        seg = load(seg_path)
        out["unsupervised"]["intrinsic"] = {
            "boundary_f1_benchmark": {
                "free_unit_dual": seg["e16_free_unit_duality"]["dual"]["f1"],
                "free_unit_affix_only": seg["e16_free_unit_duality"]["affix_only"]["f1"],
                "recurrent_substring": seg["e17_recurrent_substring"]["default"]["f1"],
                "branching_entropy": seg["e17d_branching_entropy"]["floor_grid"]["floor0.5"]["f1"],
                "unigram_1024_viterbi": seg["e17e_unigram_lm"]["vocab1024"]["viterbi"]["f1"],
                "unigram_1024_longest_match": seg["e17e_unigram_lm"]["vocab1024"]["longest_match"]["f1"],
                "unigram_4096_viterbi": seg["e17e_unigram_lm"]["vocab4096"]["viterbi"]["f1"],
                "unigram_4096_longest_match": seg["e17e_unigram_lm"]["vocab4096"]["longest_match"]["f1"],
                "standard_bpe_4096": seg["references"]["standard4096"]["f1"],
                "fst_morphvocab_4096": seg["references"]["morphvocab4096"]["f1"],
                "chance": seg["chance"]["chance_f1_for_reading"],
            },
            "em_viterbi_verdict": seg["e17c_em_viterbi"]["verdict"],
        }
        if (RESULTS / "unsupervised_pcf.json").exists():
            pcf = load(RESULTS / "unsupervised_pcf.json")
            out["unsupervised"]["pcf"] = {
                "items": pcf["items_with_gold_suffix_in_candidates"],
                "items_with_a_boundary": pcf["items_with_a_boundary"],
                "stem_conditioned_top1": pcf["stem_conditioned"]["top1"],
                "stem_conditioned_top10": pcf["stem_conditioned"]["top10"],
                "stem_conditioned_mrr": pcf["stem_conditioned"]["mrr"],
                "frequency_baseline_top1": pcf["unconditional_frequency_baseline"]["top1"],
                "frequency_baseline_top10": pcf["unconditional_frequency_baseline"]["top10"],
                "frequency_baseline_mrr": pcf["unconditional_frequency_baseline"]["mrr"],
                "exact_stem_evidence_share": round(
                    pcf["items_conditioned_on_the_exact_stem"]
                    / max(1, pcf["items_with_a_boundary"]), 3),
            }
        out["unsupervised"]["probe"] = {}
        for arm in ("standard", "standard4096"):
            p = RESULTS / f"unsupervised_probe_{arm}.json"
            if p.exists():
                blob = load(p)
                out["unsupervised"]["probe"][arm] = {
                    "mean_auc": blob["mean_auc"],
                    "null_mean": blob["within_word_label_permutation_null"]["mean"],
                    "null_ci95": blob["within_word_label_permutation_null"]["ci95"],
                }

    for n in (1024, 4096):
        arm = f"induced{n}"
        if not (RESULTS / f"bench_{arm}_s2.json").exists():
            continue
        block = {"vs_matched_standard": paired(arm, f"standard{n}"),
                 "vs_fst_morphvocab": paired(arm, f"morphvocab{n}")}
        block["verdict_vs_matched"] = verdict(block["vs_matched_standard"])
        out["unsupervised"][arm] = block
    if (RESULTS / "bench_induced1024_4k_s2.json").exists():
        rep = paired("induced1024_4k", "standard1024_4k")
        out["unsupervised"]["induced1024_4k"] = {
            "vs_standard1024_4k": rep, "verdict": verdict(rep),
            "vs_induced1024": paired("induced1024_4k", "induced1024")}

    # E20, the mechanism test.  The FST vocabulary outperformed standard BPE by
    # 0.34 bits/char at 2,000 steps.  Two explanations fit: its pieces are
    # morphological, or its pieces are finer (fertility 7.04 vs 6.26).  Two controls
    # hold the 1,066-token vocabulary and the parameter count fixed and move fertility
    # to 7.04 on its own: `standard1024_fine` disables ranked BPE merges, and
    # `induced_fert` is a dictionary-free vocabulary at the same fertility.  If either
    # reproduces the FST arm's gain, morphology was never the mechanism.
    if (RESULTS / "granularity_calibration.json").exists():
        cal = load(RESULTS / "granularity_calibration.json")
        out["granularity"] = {"target_fertility": cal["target_fst_morphvocab_fertility"],
                              "chosen_rank_cut": cal["chosen_rank_cut"]}
        pairs = [
            ("standard1024_fine", "standard1024", "2,000 steps"),
            ("standard1024_fine", "morphvocab1024", "2,000 steps"),
            ("induced_fert", "standard1024", "2,000 steps"),
            ("induced_fert", "morphvocab1024", "2,000 steps"),
            ("standard1024_fine_4k", "standard1024_4k", "4,000 steps"),
            ("standard1024_fine_4k", "morphvocab1024_4k", "4,000 steps"),
            ("induced_fert_4k", "standard1024_4k", "4,000 steps"),
            ("induced_fert_4k", "morphvocab1024_4k", "4,000 steps"),
        ]
        for arm, base, steps in pairs:
            if not ((RESULTS / f"bench_{arm}_s2.json").exists()
                    and (RESULTS / f"bench_{base}_s2.json").exists()):
                continue
            blk = paired(arm, base)
            out["granularity"][f"{arm}_vs_{base}"] = {
                "steps": steps, "paired": blk, "verdict": verdict(blk)}

    # Measure the noise floor from the existing 642-token baseline runs: the
    # across-seed spread of the primary metric sets what any arm must beat.
    std = [load(RESULTS / f"bench_standard2k_s{s}.json")["bpc_target"] for s in SEEDS]
    mean = sum(std) / len(std)
    sd = (sum((x - mean) ** 2 for x in std) / (len(std) - 1)) ** 0.5
    out["noise_floor"] = {"standard2k_bpc_target": std, "mean": round(mean, 4),
                          "sd": round(sd, 4)}
    out["summary"] = {
        "budget": "morph vocabulary vs standard BPE at 1,024 and 4,096 pieces, "
                  "parameter-matched to the 642-piece baseline",
        "verified": "FST-verified text vs token-matched random text, same tokenizer",
        "allomorph": "intrinsic rejection, no model training",
        "unsupervised": "E19: vocabularies induced from raw text with no FST, lexicon or "
                        "tags, trained at the same parameter-matched budgets; FST used "
                        "only as the evaluation answer key",
        "granularity": "E20: two controls that raise segmentation fertility to the FST "
                       "vocabulary's 7.04 with the 1,066-token vocabulary and the "
                       "parameter count held fixed, separating morphology from "
                       "segmentation granularity",
    }
    (RESULTS / "next_steps_evidence.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
