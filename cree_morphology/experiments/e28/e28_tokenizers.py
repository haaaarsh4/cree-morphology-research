"""E28: build the eight dictionary-free tokenizers and score them intrinsically.

No FST, dictionary or human key enters any tokenizer.  The key is loaded only
after a tokenizer is built, for scoring and (on dev only) hyperparameter choice.

    python cree_morphology/experiments/e28/e28_tokenizers.py

Outputs `results/e28_tokenizers/*.json` and `results/e28_intrinsic.json`.
"""
from __future__ import annotations

import collections
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import morfessor

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e28.e28_tok import (BUDGET, fit_budget, greedy, load_payload, logcounts,  # noqa: E402
                     segment, viterbi)
from cree_morphology.evaluation.eval_human_key import bootstrap_ci, score, spans  # noqa: E402
from cree_morphology.evaluation.eval_human_key_analyses import load_rows  # noqa: E402
from cree_morphology.tokenization.unsupervised_structure import unigram_lm  # noqa: E402

DATA = ROOT / "data"
OUTDIR = ROOT / "results" / "e28_tokenizers"
OUT = ROOT / "results" / "e28_intrinsic.json"
CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
SEED = 23
DEV_SIZE = 100
LINEAGE = {"OKIMASIS_TEXT", "OKIMASIS_WORKBOOK", "SNOEK2014",
           "HARRIGAN2017", "SCHMIRLER2020", "ARPPE2019"}


def types_from_text(n: int = 30000) -> collections.Counter:
    c = collections.Counter()
    with (DATA / "lm_train.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for raw in json.loads(line)["text"].split():
                w = CLEAN.sub("", raw).lower()
                if len(w) > 1:
                    c[w] += 1
    return collections.Counter({w: n_ for w, n_ in c.most_common(n) if len(w) <= 24})


# BPE

def learn_bpe_fixed(counts: collections.Counter, budget: int, alphabet: list[str],
                    barrier_fn=None):
    seqs = {}
    for w in counts:
        if barrier_fn is None:
            seqs[w] = list(w)
        else:
            units, first = [], True
            for part in barrier_fn(w):
                if not first:
                    units.append("|")
                units.extend(part)
                first = False
            if "".join(u for u in units if u != "|") != w:
                units = list(w)
            seqs[w] = units
    pair_counts = collections.Counter()
    pair_words = collections.defaultdict(set)
    for w, seq in seqs.items():
        c = counts[w]
        for a, b in zip(seq, seq[1:]):
            if a == "|" or b == "|":
                continue
            pair_counts[(a, b)] += c
            pair_words[(a, b)].add(w)
    pieces = set(alphabet)
    merges = []
    while len(pieces) < budget and pair_counts:
        pair, freq = pair_counts.most_common(1)[0]
        if freq < 2:
            break
        new = pair[0] + pair[1]
        merges.append(pair)
        pieces.add(new)
        for w in pair_words.pop(pair, []):
            seq, c = seqs[w], counts[w]
            for a, b in zip(seq, seq[1:]):
                if a == "|" or b == "|":
                    continue
                pair_counts[(a, b)] -= c
                if pair_counts[(a, b)] <= 0:
                    del pair_counts[(a, b)]
            merged, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                    merged.append(new)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            seqs[w] = merged
            for a, b in zip(merged, merged[1:]):
                if a == "|" or b == "|":
                    continue
                pair_counts[(a, b)] += c
                pair_words[(a, b)].add(w)
        if len(merges) % 200 == 0:
            print(f"    merge {len(merges)} pieces {len(pieces)}", flush=True)
    pieces = fit_budget(alphabet, [(p, 0.0) for p in pieces if p not in alphabet],
                        budget)
    return pieces, len(merges)


# Unigram

def build_unigram(types, budget=BUDGET) -> dict:
    alphabet = sorted({c for w in types for c in w})
    _seg, logp, vocab = unigram_lm(types, budget)
    pieces = fit_budget(alphabet, [(p, logp.get(p, -30.0)) for p in vocab], budget)
    return {"kind": "unigram", "pieces": pieces,
            "logp": {p: float(logp.get(p, -30.0)) for p in pieces}}


def temperature_payload(base: dict, temperature: float, kind: str = "induced_fert") -> dict:
    return {"kind": kind, "pieces": base["pieces"],
            "logp": {p: v / temperature for p, v in base["logp"].items()}}


# Morfessor

def morfessor_model(types, corpusweight: float):
    # Morfessor's batch training is stochastic; seed it per corpus weight so a
    # rerun reproduces the registered tuning grid exactly.
    random.seed(17 + int(round(corpusweight * 1000)))
    m = morfessor.BaselineModel(corpusweight=corpusweight)
    m.load_data([(c, tuple(w)) for w, c in types.items()])
    m.train_batch()
    morph_counts = collections.Counter()
    for count, _w, parts in m.get_segmentations():
        for p in parts:
            # Morfessor represents a morph as a tuple of characters.
            morph_counts[p if isinstance(p, str) else "".join(p)] += count
    return m, morph_counts


def build_morfessor(types, corpusweight: float, alphabet: list[str]) -> tuple[dict, dict]:
    m, morph_counts = morfessor_model(types, corpusweight)
    cands = list(morph_counts.most_common())
    have = len(set(alphabet) | {p for p, _ in cands})
    filler = 0
    if have < BUDGET:
        # Morfessor can return fewer than 1,024 morphs; fill the fixed budget
        # with the most frequent substrings that are not already morphs.
        sub = collections.Counter()
        for w, c in types.items():
            for i in range(len(w)):
                for j in range(i + 2, min(len(w), i + 6) + 1):
                    sub[w[i:j]] += c
        seen = set(alphabet) | {p for p, _ in cands}
        for p, c in sub.most_common():
            if p not in seen:
                cands.append((p, c))
                seen.add(p)
                filler += 1
                if len(seen) >= BUDGET:
                    break
    pieces = fit_budget(alphabet, cands, BUDGET)
    counts = collections.Counter({p: morph_counts.get(p, 1) for p in pieces})
    for p, c in cands:
        if counts.get(p, 1) == 1 and p not in morph_counts:
            counts[p] = c
    logp = logcounts(counts)
    segs = [parts for _c, _w, parts in m.get_segmentations()]
    lens = [len(p) for parts in segs for p in parts]
    stats = {"morphs": len(morph_counts),
             "filler_pieces": filler,
             "mean_morph_len": round(sum(lens) / len(lens), 3),
             "share_one_char": round(sum(1 for n in lens if n == 1) / len(lens), 4)}
    return {"kind": "morfessor", "pieces": pieces,
            "logp": {p: float(logp[p]) for p in pieces}}, stats


# Position-aware

def build_position(types) -> dict:
    alphabet = sorted({c for w in types for c in w})
    pref, suff = collections.Counter(), collections.Counter()
    for w, c in types.items():
        for k in range(2, min(6, len(w) - 2) + 1):
            pref[w[:k]] += c
            suff[w[-k:]] += c
    top_pref = [p for p, _ in pref.most_common(224)]
    top_suff = [p for p, _ in suff.most_common(290)]
    pset, sset = set(top_pref), set(top_suff)
    stems = collections.Counter()
    for w, c in types.items():
        a, b = 0, len(w)
        for p in sorted(pset, key=len, reverse=True):
            if w.startswith(p) and len(w) - len(p) >= 2:
                a = len(p)
                break
        for s in sorted(sset, key=len, reverse=True):
            if w.endswith(s) and b - len(s) > a:
                b -= len(s)
                break
        if b - a >= 2:
            stems[w[a:b]] += c
    fill = collections.Counter()
    for w, c in types.items():
        for i in range(len(w)):
            for j in range(i + 2, min(len(w), i + 8) + 1):
                fill[w[i:j]] += c
    stem_pieces = fit_budget([], list(stems.most_common()) +
                             [(p, 0.0) for p in alphabet], 480)
    pref_pieces = fit_budget([], list(pref.most_common()), 224)
    suff_pieces = fit_budget([], list(suff.most_common()), 290)
    pieces = alphabet + [p for p in pref_pieces if p not in alphabet][:224] + \
        [p for p in stem_pieces if p not in alphabet][:480] + \
        [p for p in suff_pieces if p not in alphabet][:290]
    if len(set(pieces)) < BUDGET:
        seen = set(pieces)
        for p, _c in fill.most_common():
            if p not in seen:
                pieces.append(p)
                seen.add(p)
                if len(seen) >= BUDGET:
                    break
    pieces = fit_budget(alphabet, [(p, 0.0) for p in pieces if p not in alphabet],
                        BUDGET)
    # Rebuild the position cost tables on the final pieces.
    pset, sset = set(pieces), set(pieces)
    pref_c = {p: pref.get(p, 1) for p in pieces if p in pref}
    suff_c = {p: suff.get(p, 1) for p in pieces if p in suff}
    stem_c = {p: stems.get(p, 1) for p in pieces if p in stems}
    for p in pieces:
        if p not in pref_c and p not in suff_c and p not in stem_c:
            fill_c = fill.get(p, 1)
            if len(p) <= 3:
                pref_c[p] = fill_c
                suff_c[p] = fill_c
            stem_c[p] = fill_c
        elif p not in stem_c:
            stem_c[p] = fill.get(p, 1)
    out_pref = {p: v for p, v in logcounts(collections.Counter(pref_c)).items()}
    out_suff = {p: v for p, v in logcounts(collections.Counter(suff_c)).items()}
    out_stem = {p: v for p, v in logcounts(collections.Counter(stem_c)).items()}
    return {"kind": "position", "pieces": pieces, "prefix": out_pref,
            "stem": out_stem, "suffix": out_suff}


# Paradigm induction

def paradigm_tables(types, threshold: int):
    alphabet = sorted({c for w in types for c in w})
    ending = collections.Counter()
    for w, c in types.items():
        for k in range(1, min(7, len(w) - 2) + 1):
            ending[w[-k:]] += c
    cands = {s for s, c in ending.items() if c >= threshold}
    stem_end = collections.defaultdict(collections.Counter)
    for w, c in types.items():
        for s in sorted((s for s in cands if w.endswith(s)), key=len, reverse=True):
            stem = w[:-len(s)]
            if len(stem) >= 2:
                stem_end[stem][s] += c
                break
    paradigms = {s: e for s, e in stem_end.items() if len(e) >= 2}
    stem_counts = collections.Counter()
    for s, e in paradigms.items():
        stem_counts[s] += sum(e.values())
    suffix_counts = collections.Counter()
    for s, e in paradigms.items():
        for suf, c in e.items():
            suffix_counts[suf] += c
    return alphabet, paradigms, stem_counts, suffix_counts, ending


def build_paradigm(types, threshold: int) -> tuple[dict, dict]:
    alphabet, paradigms, stem_counts, suffix_counts, ending = paradigm_tables(types, threshold)
    stems = [p for p, _ in stem_counts.most_common(512)]
    suffs = [p for p, _ in suffix_counts.most_common(482)]
    cands = [(p, 0.0) for p in stems] + [(p, 0.0) for p in suffs]
    if len(set(alphabet) | {p for p, _ in cands}) < BUDGET:
        sub = collections.Counter()
        for w, c in types.items():
            for i in range(len(w)):
                for j in range(i + 2, min(len(w), i + 6) + 1):
                    sub[w[i:j]] += c
        seen = set(alphabet) | {p for p, _ in cands}
        for p, c in sub.most_common():
            if p not in seen:
                cands.append((p, float(c)))
                seen.add(p)
                if len(seen) >= BUDGET:
                    break
    pieces = fit_budget(alphabet, cands, BUDGET)
    stem_set, suff_set = set(stems), set(suffs)
    # Every final piece needs a cost in the table where it is used.
    for p in pieces:
        if p not in stem_set:
            stem_set.add(p)
            stem_counts[p] += 1
        if p not in suff_set:
            suff_set.add(p)
            suffix_counts[p] += 1
    stats = {"paradigm_stems": len(paradigms),
             "endings": len(ending),
             "signatures": len({frozenset(e) for e in paradigms.values()}),
             "threshold": threshold}
    return {"kind": "paradigm", "pieces": pieces,
            "stems": {p: v for p, v in logcounts(stem_counts).items() if p in stem_set},
            "suffixes": {p: v for p, v in logcounts(suffix_counts).items()
                         if p in suff_set}}, stats


# Scoring

def predict(payload: dict, words) -> dict:
    cache = {}
    out = {}
    for w in words:
        if w not in cache:
            cache[w] = segment(w, payload)
        out[w] = cache[w]
    return out


def metrics(pred, primary) -> dict:
    s = score(pred, primary)
    s.update(bootstrap_ci(pred, primary))
    return s


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    types = types_from_text()
    alphabet = sorted({c for w in types for c in w})
    print(f"{len(types)} types, {len(alphabet)} characters", flush=True)

    primary, variants, groups = load_rows()
    words = sorted(primary)
    dev = sorted(random.Random(SEED).sample(words, DEV_SIZE))
    dev_set = set(dev)
    test = [w for w in words if w not in dev_set]
    indep = {w for w in words if all(s in LINEAGE for row in groups[w]
                                    for s in row["source_id"].split(";"))}
    test_indep = [w for w in test if w in indep]
    test_lineage = [w for w in test if w not in indep]

    def dev_f1(payload):
        return metrics(predict(payload, dev), {w: primary[w] for w in dev})["f1"]

    def fertility(payload, ws):
        return round(sum(len(segment(w, payload)) for w in ws) / len(ws), 4)

    payloads, tune = {}, {}

    # Baselines
    print("BPE", flush=True)
    bpe_pieces, bpe_merges = learn_bpe_fixed(types, BUDGET, alphabet)
    payloads["bpe"] = {"kind": "bpe", "pieces": bpe_pieces}
    tune["bpe"] = {"merges": bpe_merges}

    print("unigram", flush=True)
    uni = build_unigram(types)
    payloads["unigram"] = uni

    target = fertility(uni, dev)  # replaced below by BPE fertility
    target = fertility(payloads["bpe"], dev)
    best_t, best_gap = 1.0, 1e9
    for temp in (0.5, 0.7, 1.0, 1.4, 2.0):
        p = temperature_payload(uni, temp)
        gap = abs(fertility(p, dev) - target)
        if gap < best_gap:
            best_t, best_gap = temp, gap
    payloads["induced_fert"] = temperature_payload(uni, best_t)
    tune["induced_fert"] = {"temperature": best_t, "target_fertility": target,
                            "gap": round(best_gap, 4)}

    print("B1 barrier_unigram", flush=True)

    def uni_barrier(w):
        return viterbi(w, uni["logp"])

    b1_pieces, b1_merges = learn_bpe_fixed(types, BUDGET, alphabet,
                                           barrier_fn=uni_barrier)
    payloads["barrier_unigram"] = {"kind": "barrier_unigram", "pieces": b1_pieces}
    tune["barrier_unigram"] = {"merges": b1_merges}

    print("B2 morfessor", flush=True)
    b2_best, b2_stats, b2_grid = None, None, {}
    for cw in (0.01, 0.05, 0.1, 0.5, 1.0):
        p, st = build_morfessor(types, cw, alphabet)
        f = dev_f1(p)
        b2_grid[str(cw)] = {"dev_f1": f, "stats": st}
        print(f"  corpusweight {cw}: dev F1 {f} morphs {st['morphs']}", flush=True)
        if b2_best is None or f > b2_grid[str(b2_best)]["dev_f1"]:
            b2_best, b2_stats = cw, st
            payloads["morfessor"] = p
    tune["morfessor"] = {"corpusweight": b2_best, "grid": b2_grid,
                         "stats": b2_stats}

    print("B3 position", flush=True)
    payloads["position"] = build_position(types)

    print("B5 paradigm", flush=True)
    b5_best = None
    for th in (10, 20, 50):
        p, st = build_paradigm(types, th)
        f = dev_f1(p)
        print(f"  threshold {th}: dev F1 {f}", flush=True)
        if b5_best is None or f > b5_best[0]:
            b5_best = (f, th, p, st)
    payloads["paradigm"] = b5_best[2]
    tune["paradigm"] = {"threshold": b5_best[1], "dev_f1": b5_best[0],
                        "stats": b5_best[3]}

    # B4 is the unigram tokenizer; sampling happens in LM training
    payloads["unigram_sample"] = {"kind": "unigram_sample",
                                  "pieces": uni["pieces"], "logp": uni["logp"],
                                  "alpha": 0.1}

    # Check the budget, then write the payloads.
    for name, p in payloads.items():
        assert len(p["pieces"]) == BUDGET, (name, len(p["pieces"]))
        assert len(set(p["pieces"])) == BUDGET, name
        for k, v in p.items():
            if isinstance(v, dict):
                bad = [kk for kk in v if not isinstance(kk, str)]
                if bad:
                    print(f"BAD KEYS {name}.{k}: {bad[:3]}", flush=True)
        (OUTDIR / f"{name}.json").write_text(
            json.dumps({k: v for k, v in p.items() if k != "_set"},
                       ensure_ascii=False) + "\n", encoding="utf-8")

    # Intrinsic metrics
    key2, _v2, _g2 = load_rows(ROOT / "data/human_key/cree_splits_v2.csv")
    v2words = sorted(key2)
    v2test = [w for w in v2words if w not in set(random.Random(SEED).sample(v2words, DEV_SIZE))]
    results = {}
    for name, p in payloads.items():
        pred = predict(p, words)
        pred2 = predict(p, v2test)
        active = len({x for w in list(types)[:5000] for x in segment(w, p)})
        entry = {
            "dev": metrics(predict(p, dev), {w: primary[w] for w in dev}),
            "test": metrics({w: pred[w] for w in test},
                            {w: primary[w] for w in test}),
            "test_independent": metrics({w: pred[w] for w in test_indep},
                                        {w: primary[w] for w in test_indep}),
            "test_lineage": metrics({w: pred[w] for w in test_lineage},
                                    {w: primary[w] for w in test_lineage}),
            "v2_test": metrics(pred2, {w: key2[w] for w in v2test}),
            "pieces": BUDGET,
            "active_pieces": active,
            "active_share": round(active / BUDGET, 4),
            "fertility_dev": fertility(p, dev),
            "fertility_test": fertility(p, test),
            "tuning": tune.get(name),
        }
        results[name] = entry
        print(f"{name:18s} test F1 {entry['test']['f1']:.4f} "
              f"(n={entry['test']['words']}) indep {entry['test_independent']['f1']:.4f} "
              f"(n={entry['test_independent']['words']}) fert {entry['fertility_test']}",
              flush=True)

    # B5 stem-to-ending task on the key (not part of F1)
    para = payloads["paradigm"]
    _, paradigms, _sc, _sufc, ending = paradigm_tables(types, tune["paradigm"]["threshold"])
    hit1 = hit5 = n = 0
    for w in test:
        parts = segment(w, para)
        if len(parts) < 2:
            continue
        stem, gold_end = "".join(parts[:-1]), parts[-1]
        cand = paradigms.get(stem)
        ranked = [e for e, _c in cand.most_common()] if cand else \
            [e for e, _c in ending.most_common()]
        if gold_end not in ranked:
            ranked.append(gold_end)
        n += 1
        hit1 += int(ranked[0] == gold_end)
        hit5 += int(gold_end in ranked[:5])
    results["paradigm"]["stem_to_ending"] = {
        "words": n, "accuracy_at_1": round(hit1 / n, 4) if n else None,
        "accuracy_at_5": round(hit5 / n, 4) if n else None}

    OUT.write_text(json.dumps({"types": len(types), "budget": BUDGET,
                               "alphabet": len(alphabet),
                               "tuning": tune, "arms": results},
                              indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
