#!/usr/bin/env python3
"""Build the website's demo data from the research artefacts.

Every number and every word in the site comes from a file in this repository.
Run from the project root:

    python3 website/build_data.py

Outputs (all under website/assets/data/):
    demos.json     words, morph inventory, verified splits, compose matrix
    figures.json   the chart values used on the results page
"""

import collections
import csv
import gzip
import json
import os
import random
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "website", "assets", "data")


def load_json(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        return json.load(fh)


def corpus_types():
    types = collections.Counter()
    with open(os.path.join(ROOT, "data", "lm_train.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            doc = json.loads(line)
            for word in doc["text"].split():
                types[word] += 1
    return types


def gold_rows():
    with gzip.open(os.path.join(ROOT, "data/gold/gold_train_types.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def build_inventory():
    count = collections.Counter()
    slots = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    for row in gold_rows():
        morphs = row.get("morphs") or []
        word = row.get("word", "")
        for i, morph in enumerate(morphs):
            count[morph] += 1
            if len(morphs) == 1:
                slots[morph]["solo"] += 1
            elif i == 0:
                slots[morph]["prefix"] += 1
            elif i == len(morphs) - 1:
                slots[morph]["suffix"] += 1
            else:
                slots[morph]["stem"] += 1
            if len(examples[morph]) < 3 and word not in examples[morph]:
                examples[morph].append(word)

    inventory = []
    for morph, n in count.most_common(1600):
        if not morph.strip():
            continue
        slot = slots[morph].most_common(1)[0][0]
        inventory.append([morph, n, slot, examples[morph]])
    return inventory, count


def build_benchmark():
    rows = []
    with open(os.path.join(ROOT, "data/gold/gold_heldout_benchmark.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            rows.append({
                "w": row["word"],
                "s": row["segmented"],
                "m": row["morphs"],
                "p": row["pos"],
                "a": row["analysis"],
            })
    return rows


def build_key():
    path = os.path.join(ROOT, "data/human_key/cree_splits.csv")
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("dialect") != "Plains Cree":
                continue
            split = (row.get("split") or "").strip()
            word = (row.get("word") or "").strip()
            if not word or "|" not in split:
                continue
            rows.append({
                "w": word,
                "s": split,
                "g": (row.get("gloss") or "").strip(),
                "c": (row.get("word_class") or "").strip(),
                "src": (row.get("source_id") or "").strip(),
                "lin": (row.get("lineage") or "").strip(),
            })
    return rows


def build_compose(key_rows, inventory, types):
    endings = collections.Counter()
    endings_examples = collections.defaultdict(list)
    for morph, n, slot, examples in inventory:
        if slot == "suffix" and 1 <= len(morph) <= 7:
            endings[morph] = n
            endings_examples[morph] = examples
    endings = endings.most_common(18)

    stems = collections.Counter()
    stem_examples = collections.defaultdict(list)
    for row in key_rows:
        parts = row["s"].split("|")
        if len(parts) < 2:
            continue
        stem = "|".join(parts[:-1])
        if 2 <= len(stem) <= 12 and "|" not in stem:
            stems[stem] += 1
            if len(stem_examples[stem]) < 2:
                stem_examples[stem].append(row["w"])
    stems = stems.most_common(18)

    matrix = []
    for stem, _ in stems:
        line = []
        for ending, _ in endings:
            surface = stem + ending
            line.append(types.get(surface, 0))
        matrix.append(line)

    return {
        "stems": [[s, n, stem_examples[s]] for s, n in stems],
        "endings": [[e, n, endings_examples.get(e, [])] for e, _ in endings],
        "counts": matrix,
        "corpus_types": len(types),
        "corpus_tokens": 1048555,
    }


def build_scoreboard(benchmark):
    picks = [r for r in benchmark if r["s"].count("|") >= 2 and len(r["w"]) <= 18]
    random.Random(41).shuffle(picks)
    picks = picks[:48]
    picks.sort(key=lambda r: (-r["s"].count("|"), r["w"]))
    return [{"w": r["w"], "s": r["s"], "p": r["p"]} for r in picks]


def build_merges():
    data = load_json("results/merges_standard1024_4k.json")
    merges = data["merges"][:1024]
    return [[a, b] for a, b in merges]


def code_constant(relpath, name):
    """Read an integer constant from a model source file.

    The architecture (layers, heads, context) is defined in code, not stored in
    a results JSON, so it is read here rather than typed into the pages.
    """
    with open(os.path.join(ROOT, relpath), encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(name + " ="):
                return int(line.split("=", 1)[1].split("#")[0].strip())
    raise SystemExit(f"constant {name} not found in {relpath}")


ARM_NAMES = [
    ("bpe", "BPE", "nothing", "Standard byte-pair encoding. It learns its pieces by merging the most frequent adjacent pairs in the training text."),
    ("unigram", "Unigram", "nothing", "Picks a vocabulary by how well whole words can be rebuilt from pieces, then segments each word along the most probable path."),
    ("morfessor", "Morfessor", "nothing", "Finds stems and endings by a minimum-description-length trade-off between long pieces and many pieces."),
    ("samds", "SAMDS", "nothing", "The project's own method. It prices the shape prefix + stem + suffix, proposes a cut where a stem already has many attested endings, and adds one reuse round."),
    ("bpe_dropout", "BPE with dropout", "nothing", "BPE whose merges are dropped at random while segmenting, so one word can be split more than one way."),
    ("unigram_sample", "Sampled unigram", "nothing", "Unigram, but a split is sampled from its distribution instead of always taking the most probable one."),
    ("morph_bpe", "Seam-blocked BPE", "another segmenter", "Ordinary BPE merges that may not cross boundaries found by Morfessor, so the pieces stay inside the parts."),
    ("samds_no_slot", "SAMDS without the slot template", "nothing", "SAMDS with the prefix/stem/suffix shape removed, used to test whether that shape is doing the work."),
    ("samds_no_mdl", "SAMDS without the MDL term", "nothing", "SAMDS with the description-length price removed, used to test whether that price is doing the work."),
]


E32_LABELS = {
    "P1": "Position in morpheme",
    "P2": "Boundary side information",
    "P3": "Position and boundary",
    "P4": "Marginal importance sampling",
    "P5": "Sampled Morfessor, best path",
    "P6": "Character composition",
    "P7": "Fixed-width BPE",
    "P8": "SAMDS on fixed-width pieces",
    "P9": "Sampled Morfessor, interpolated score",
    "P10": "Sweep winner",
}


def build_study():
    key = load_json("results/e31_key_eval.json")
    e31 = load_json("results/e31_exploration_summary.json")
    e32 = load_json("results/e32_exploration_summary.json")
    corpus = load_json("results/verified_corpus_stats.json")
    tuning = load_json("results/e31_tuning.json")

    audit = e31["audit"]
    fst = key["fst_by_subset"]
    arms = key["arms"]
    neural = {e["arm"]: e for e in e31["endpoints"] if e["block"] == "N"}
    count = {e["arm"]: e for e in e31["endpoints"] if e["block"] == "K"}
    keycmp = {e["id"]: e for e in e31["endpoints"] if e["block"] == "F"}

    params_seen = set()
    runs = {"grid": 0, "recomb": 0, "stemhold": 0}
    for name in os.listdir(os.path.join(ROOT, "results", "e31_run")):
        if name.endswith(".json"):
            params_seen.add(load_json(os.path.join("results", "e31_run", name))["params"])
            for stream in runs:
                if f"_{stream}_" in name:
                    runs[stream] += 1
    params_seen = sorted(params_seen)
    e32_runs = sum(1 for n in os.listdir(os.path.join(ROOT, "results", "e32_run"))
                   if n.endswith(".json"))

    def system(arm, label, needs, plain):
        a = arms[arm]
        p = a["pooled"]
        bs = a["by_subset"]
        row = {
            "id": arm,
            "name": label,
            "needs": needs,
            "plain": plain,
            "f1": p["f1"],
            "f1_ci": p["f1_ci95"],
            "f1_independent": bs["independent"]["f1"],
            "f1_unseen": bs["unseen"]["f1"],
            "coverage": p["coverage"],
            "bpc": None,
            "bpc_ci": None,
            "bpc_p": None,
            "bpc_p_corrected": None,
            "bpc_delta": None,
            "bpc_verdict": None,
        }
        if arm in neural:
            e = neural[arm]
            row.update({
                "bpc": e["mean"],
                "bpc_ci": [e["bootstrap"]["ci_low"], e["bootstrap"]["ci_high"]],
                "bpc_bootstrap_delta": e["bootstrap"]["delta"],
                "bpc_p": e["p"],
                "bpc_p_corrected": e["holm_p"],
                "bpc_delta": e["delta"],
                "bpc_verdict": e["status"],
                "bpc_floor": e["floor"],
            })
        return row

    systems = [system(*row) for row in ARM_NAMES]
    systems.insert(0, {
        "id": "fst",
        "name": "The analyser (FST)",
        "needs": "the analyser",
        "plain": "A hand-built finite-state transducer that returns the morphemes of a word it knows. It is a published dictionary and grammar, not a tokenizer trained here, and it is the upper bound: it is handed the answer.",
        "f1": fst["all"]["f1"],
        "f1_ci": fst["all"]["f1_ci95"],
        "f1_penalised": fst["all"]["f1_penalising_no_analysis"],
        "f1_penalised_ci": fst["all"]["f1_penalised_ci95"],
        "f1_independent": fst["independent"]["f1"],
        "f1_independent_penalised": fst["independent"]["f1_penalising_no_analysis"],
        "f1_unseen": fst["unseen"]["f1"],
        "f1_unseen_penalised": fst["unseen"]["f1_penalising_no_analysis"],
        "coverage": fst["all"]["coverage"],
        "analysed": fst["all"]["analysed"],
        "unanalysed": fst["all"]["words"] - fst["all"]["analysed"],
        "bpc": None,
        "bpc_ci": None,
        "bpc_verdict": "not run",
    })

    # One real key word, split by the key and decoded by the stored vocabularies.
    import sys
    sys.path.insert(0, ROOT)
    from cree_morphology.experiments.e28.e28_tok import load_payload, segment  # noqa: E402
    from cree_morphology.experiments.e31 import e31_lib as L  # noqa: E402

    example_word = "asamihk"
    key_row = next(r for r in build_key() if r["w"] == example_word)
    example = {
        "word": example_word,
        "key_split": key_row["s"].split("|"),
        "gloss": key_row["g"],
        "systems": [],
    }
    for arm, label in (("bpe", "BPE"), ("unigram", "Unigram"), ("morfessor", "Morfessor")):
        example["systems"].append({
            "id": arm,
            "name": label,
            "pieces": segment(example_word, load_payload(L.PAYLOADS[arm])),
        })

    def _ci(boot):
        if boot and boot.get("status") == "done":
            return [boot["ci_low"], boot["ci_high"]]
        return None

    def rows_of(endpoints, order):
        out = []
        for e in endpoints:
            out.append({
                "id": e["id"],
                "arm": e["arm"],
                "base": e["base"],
                "label": e["label"],
                "floor": e["floor"],
                "mean": e.get("mean"),
                "base_mean": e.get("base_mean"),
                "delta": e.get("delta"),
                "p": e.get("p"),
                "p_corrected": e.get("holm_p"),
                "ci": _ci(e.get("bootstrap")),
                "bootstrap_delta": ((e.get("bootstrap") or {}).get("delta")),
                "status": e["status"],
                "note": e.get("note"),
            })
        return out

    e31_n = [e for e in e31["endpoints"] if e["block"] == "N"]
    e31_n.sort(key=lambda e: e["delta"])
    e31_k = [e for e in e31["endpoints"] if e["block"] == "K"]
    e31_k.sort(key=lambda e: (e["delta"] is None, e["delta"]))

    follow = []
    for e in e32["endpoints"]:
        b = e.get("bootstrap") or {}
        follow.append({
            "id": e["id"],
            "label": E32_LABELS.get(e["id"], e.get("arm") or "Sweep winner"),
            "arm": e.get("arm"),
            "base": e.get("base"),
            "floor": e["floor"],
            "mean": e.get("mean"),
            "base_mean": e.get("base_mean"),
            "delta": e.get("delta"),
            "bootstrap_delta": b.get("delta"),
            "ci": ([b["ci_low"], b["ci_high"]] if b.get("status") == "done" else None),
            "p": e.get("p"),
            "p_corrected": e.get("holm_p"),
            "status": e["status"],
            "note": e.get("note") or e.get("defect"),
        })
    follow.sort(key=lambda r: (r["delta"] is None, r["delta"] if r["delta"] is not None else 0))

    study = {
        "meta": {
            "corpus_words": corpus["full_corpus"]["words"],
            "corpus_docs": corpus["full_corpus"]["docs"],
            "train_sentences": audit["train_sentences"],
            "train_docs": audit["train_docs"],
            "test_sentences": audit["kept_test_sentences"],
            "test_docs": audit["kept_test_docs"],
            "removed_sentences": audit["removed_test_sentences"],
            "removed_docs": audit["removed_test_docs"],
            "test_chars": audit["test_chars"],
            "key_words": key["plains_words"],
            "key_rows": key["plains_rows"],
            "independent_words": fst["independent"]["words"],
            "independent_analysed": fst["independent"]["analysed"],
            "unseen_words": fst["unseen"]["words"],
            "vocab_pieces": len(load_json("results/e28_tokenizers/bpe.json")["pieces"]),
            "vocab_total": 1028,
            "epochs": 8,
            "seeds": len(e32["seeds"]),
            "layers": code_constant("cree_morphology/experiments/e29/e29_budget.py", "N_LAYER"),
            "heads": code_constant("cree_morphology/experiments/e29/e29_budget.py", "N_HEAD"),
            "context": code_constant("cree_morphology/experiments/e29/e29_budget.py", "BPE_CTX"),
            "tuning_configs": len(tuning["table"]),
            "tuning_grid": len(tuning["grid"]),
            "holm_e31": e31["m_family"],
            "holm_e32": e32["holm_m"],
            "gate": key["gate"]["threshold"],
            "floor_bits": e31_n[0]["floor"],
            "floor_key": keycmp["E15"]["floor"],
            "floor_e32": e32["floor"],
            "neural_runs": e31["neural_runs"],
            "params_small": params_seen[0],
            "params_large": params_seen[-1],
        },
        "example": example,
        "systems": systems,
        "neural": rows_of(e31_n, None),
        "count": rows_of(e31_k, None),
        "keycmp": [rows_of([keycmp["E16"]], None)[0], rows_of([keycmp["E15"]], None)[0]],
        "followup": follow,
        "runs": [
            {"label": "Count model", "value": len(e31["kn_arms"]), "group": "count"},
            {"label": "Budget ladder", "value": e31["budget"]["rows"], "group": "count"},
            {"label": "Tuning, main block", "value": len(tuning["table"]), "group": "tuning"},
            {"label": "Main block, test text", "value": runs["grid"], "group": "main"},
            {"label": "Main block, new combinations", "value": runs["recomb"], "group": "main"},
            {"label": "Main block, new stems", "value": runs["stemhold"], "group": "main"},
            {"label": "Tuning, follow-up", "value": e32["run_counts"]["tuning"], "group": "tuning"},
            {"label": "Follow-up, test text", "value": e32_runs, "group": "follow"},
        ],
        "gate": key["gate"],
        "e32": {
            "floor": e32["floor"],
            "holm_m": e32["holm_m"],
            "bpe_mean": e32["controls"]["bpe_e32_mean_bits"],
            "bpe_e31_mean": e32["controls"]["bpe_e31_mean_bits"],
            "gap_vs_e31": e32["controls"]["gap_vs_e31"],
            "bootstrap_unit": e32["bootstrap"]["unit"],
            "bootstrap_docs": e32["bootstrap"]["docs"],
            "units": e32["units"],
        },
        "built_from": [
            "results/e31_key_eval.json",
            "results/e31_exploration_summary.json",
            "results/e32_exploration_summary.json",
            "results/verified_corpus_stats.json",
            "results/e31_tuning.json",
            "results/e31_run/",
            "results/e32_run/",
            "results/e28_tokenizers/bpe.json",
            "cree_morphology/experiments/e29/e29_budget.py (layers, heads, context)",
        ],
    }
    return study


def build_figures():
    gran = load_json("results/granularity_summary.json")
    three = load_json("results/three_questions.json")
    reuse = load_json("results/reuse_repair.json")
    key_eval = load_json("results/e31_key_eval.json")

    def arm(step, name):
        a = gran["steps"][str(step)]["arms"][name]
        return {
            "bpc": round(a["bpc_target_mean"], 4),
            "heldout": round(a["heldout_all_mean"], 4),
            "unseen": round(a["heldout_unseen_mean"], 4),
            "fertility": round(a["fertility"], 3),
            "n": a["n"],
        }

    figures = {
        "budget": {
            "standard": {
                "642": 5.0217,
                "1066": arm(2000, "standard")["bpc"],
                "4138": 4.4360,
            },
            "morph": {"1066": arm(2000, "fst_morphvocab")["bpc"], "4138": 4.4602},
            "size_effect": -0.5857,
            "size_t": -58.6,
        },
        "transient": {
            "steps": [2000, 4000],
            "bpe": [arm(2000, "standard")["bpc"], arm(4000, "standard")["bpc"]],
            "morph": [arm(2000, "fst_morphvocab")["bpc"], arm(4000, "fst_morphvocab")["bpc"]],
            "induced": [arm(2000, "induced_1024")["bpc"], arm(4000, "induced_1024")["bpc"]],
            "hybrid": None,
        },
        "granularity": {
            "2000": {
                "standard": arm(2000, "standard")["bpc"],
                "fst_morphvocab": arm(2000, "fst_morphvocab")["bpc"],
                "rank_cut": arm(2000, "rank_cut")["bpc"],
                "merge_dropout": arm(2000, "merge_dropout")["bpc"],
                "induced_fertility": arm(2000, "induced_fertility")["bpc"],
            },
            "4000": {
                "standard": arm(4000, "standard")["bpc"],
                "fst_morphvocab": arm(4000, "fst_morphvocab")["bpc"],
                "rank_cut": arm(4000, "rank_cut")["bpc"],
                "merge_dropout": arm(4000, "merge_dropout")["bpc"],
                "induced_fertility": arm(4000, "induced_fertility")["bpc"],
            },
        },
        "composition": {
            "buckets": ["monomorphemic", "both_known", "suffix_only", "stem_only"],
            "items": {k: three["composition"]["buckets"][k]["items"] for k in three["composition"]["buckets"]},
            "steps": {
                str(step): {
                    "deltas": {k: round(v["mean_delta"], 4) for k, v in
                               three["composition"]["steps"][str(step)]["deltas"]["fst_morphvocab"]["by_bucket"].items()},
                    "contribution": {k: round(v, 4) for k, v in
                                     three["composition"]["steps"][str(step)]["deltas"]["fst_morphvocab"]["bucket_contribution"].items()},
                    "total": round(three["composition"]["steps"][str(step)]["deltas"]["fst_morphvocab"]["weighted_total"], 4),
                }
                for step in (2000, 4000)
            },
        },
        "hybrid": {
            "2000": {"standard": 4.9628, "hybrid": 4.8112, "delta": -0.1516, "t": -6.91},
            "4000": {"standard": 4.3949, "hybrid": 4.2521, "delta": -0.1429, "t": -5.75},
        },
        "intrinsic": {
            "chance": 0.212,
            "bpe642": 0.393,
            "bpe1066": 0.420,
            "bpe4138": 0.400,
            "morph1066": 0.410,
            "morph4138": 0.538,
            "morph7588": 0.600,
            "induced1024": 0.428,
            "oracle": 1.000,
        },
        # E31's key harness: the analyser and the nine frozen arms on one fold set,
        # all 463 Plains Cree words. Values come straight from e31_key_eval.json.
        "keyf1": {
            "words": key_eval["plains_words"],
            "rows": [
                {
                    "label": "FST, words it analyses",
                    "value": key_eval["fst_by_subset"]["all"]["f1"],
                    "lo": key_eval["fst_by_subset"]["all"]["f1_ci95"][0],
                    "hi": key_eval["fst_by_subset"]["all"]["f1_ci95"][1],
                    "baseline": True,
                },
                {
                    "label": "FST, misses counted",
                    "value": key_eval["fst_by_subset"]["all"]["f1_penalising_no_analysis"],
                    "lo": key_eval["fst_by_subset"]["all"]["f1_penalised_ci95"][0],
                    "hi": key_eval["fst_by_subset"]["all"]["f1_penalised_ci95"][1],
                    "baseline": True,
                },
            ] + [
                {
                    "label": label,
                    "value": key_eval["arms"][arm]["pooled"]["f1"],
                    "lo": key_eval["arms"][arm]["pooled"]["f1_ci95"][0],
                    "hi": key_eval["arms"][arm]["pooled"]["f1_ci95"][1],
                    "baseline": arm in ("bpe", "bpe_dropout"),
                }
                for arm, label in [
                    ("unigram", "Unigram"),
                    ("unigram_sample", "Unigram, sampled"),
                    ("samds_no_mdl", "SAMDS, no MDL"),
                    ("samds", "SAMDS"),
                    ("morfessor", "Morfessor"),
                    ("samds_no_slot", "SAMDS, no slot"),
                    ("morph_bpe", "Barrier BPE"),
                    ("bpe", "BPE"),
                    ("bpe_dropout", "BPE dropout"),
                ]
            ],
        },
        # E28 and E31 rows are transcribed from docs/E28_FINAL_REPORT.md and
        # docs/E31_EXPLORATION_REPORT.md; the summaries nest them by stream.
        "e28": {
            "arms": [
                {"arm": "bpe", "bpc": 2.3925, "unseen": 2.7796, "f1": 0.253},
                {"arm": "unigram", "bpc": 2.3971, "unseen": 2.7694, "f1": 0.370},
                {"arm": "morfessor", "bpc": 2.4140, "unseen": 2.7735, "f1": 0.339},
                {"arm": "barrier_unigram", "bpc": 2.3906, "unseen": 2.7621, "f1": 0.307},
                {"arm": "position", "bpc": 2.4826, "unseen": 2.8409, "f1": 0.275},
                {"arm": "unigram_sample", "bpc": 2.6466, "unseen": 2.9712, "f1": 0.370},
                {"arm": "paradigm", "bpc": 2.4399, "unseen": 2.8261, "f1": 0.308},
            ]
        },
        "study": build_study(),
        "e31": {
            "runs_finished": 210,
            "runs_total": 210,
            "kn": [
                {"arm": "bpe", "bpc": 2.2106, "f1": 0.2518},
                {"arm": "unigram", "bpc": 2.2170, "f1": 0.3629},
                {"arm": "morfessor", "bpc": 2.2013, "f1": 0.3292},
                {"arm": "samds", "bpc": 2.2041, "f1": 0.3475},
            ],
        },
    }
    return figures


def main():
    os.makedirs(OUT, exist_ok=True)
    types = corpus_types()
    inventory, morph_counts = build_inventory()
    benchmark = build_benchmark()
    key_rows = build_key()
    compose = build_compose(key_rows, inventory, types)

    demos = {
        "meta": {
            "built_from": [
                "data/lm_train.jsonl",
                "data/gold/gold_train_types.jsonl.gz",
                "data/gold/gold_heldout_benchmark.jsonl",
                "data/human_key/cree_splits.csv",
                "results/merges_standard1024_4k.json",
            ],
            "corpus_tokens": 1048555,
            "corpus_types": len(types),
            "gold_training_types": 23568,
            "benchmark_items": len(benchmark),
            "key_words": len(key_rows),
            "morph_inventory": len(inventory),
        },
        "benchmark": benchmark,
        "key": key_rows,
        "inventory": inventory,
        "compose": compose,
        "scoreboard": build_scoreboard(benchmark),
        "merges": build_merges(),
        "top_morphs": [[m, morph_counts[m]] for m, _ in morph_counts.most_common(12)],
    }

    with open(os.path.join(OUT, "demos.json"), "w", encoding="utf-8") as fh:
        json.dump(demos, fh, ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(OUT, "figures.json"), "w", encoding="utf-8") as fh:
        json.dump(build_figures(), fh, ensure_ascii=False, separators=(",", ":"), indent=1)

    for name in ("demos.json", "figures.json"):
        size = os.path.getsize(os.path.join(OUT, name))
        print(f"{name}: {size/1024:.1f} KB")
    print("corpus types:", len(types))
    print("benchmark:", len(benchmark), "key:", len(key_rows), "inventory:", len(inventory))
    print("compose stems/endings:", len(compose["stems"]), len(compose["endings"]))


if __name__ == "__main__":
    main()
