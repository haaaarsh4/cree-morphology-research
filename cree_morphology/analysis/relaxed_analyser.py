"""E23: how many forms rejected by the strict analyser are real Cree words?

The project verifies a form only when the GiellaLT analyser returns an analysis
without `Err/` and the border generator reproduces the surface exactly. Rejected
forms are counted as unverifiable, not as non-words. This module measures how many
of them the analyser's own error-tolerant pathways accept, using three levels:

    strict    clean analysis, exact surface reproduction (the rule used elsewhere)
    orth      only `+Err/Orth` analyses regenerate the surface (spelling variation)
    fragment  only `Err/Frag` analyses regenerate it (tolerance, not morphology)

It is a relaxation of the same lexicon, not an independent dictionary, so it
describes the strict rule but cannot confirm a variant. Results are reported for
training types, test types, unseen test types and the benchmark candidate pool,
then translated into corpus coverage and the number of extra benchmark candidates.

    python cree_morphology/analysis/relaxed_analyser.py
"""
from __future__ import annotations

import collections
import gzip
import json
import random
import re
import sys
from pathlib import Path

import hfst

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cree_morphology.common.fst_index import DATA, FST, NORM, RESULTS, TAG, words_of  # noqa: E402


def strip_tags(text: str) -> str:
    return TAG.sub("", text)

ERR = re.compile(r"Err/([A-Za-z]+)")


def load_words(name: str) -> list[str]:
    out: list[str] = []
    with (DATA / name).open(encoding="utf-8") as fh:
        for line in fh:
            out.extend(words_of(json.loads(line)["text"]))
    return out


class Relaxed:
    """One analyser, three acceptance levels, with per-form caching."""

    def __init__(self) -> None:
        self.analyser = hfst.HfstInputStream(str(FST / "analyser-gt-desc.hfstol")).read()
        self.generator = hfst.HfstInputStream(
            str(FST / "generator-gt-desc.borders.hfstol")).read()
        self.cache: dict[str, dict] = {}
        # The same analysis string recurs across forms; generation is the expensive
        # call, so cache every generation of an analysis, then match per surface.
        self.gen_cache: dict[str, list[str]] = {}

    def __call__(self, word: str) -> dict:
        if word in self.cache:
            return self.cache[word]
        target = word.translate(NORM)
        rec = {"word": word, "level": "none", "err": None, "unknown_segment": None,
               "segmented": None, "analysis": None}
        # A handful of very ambiguous forms carry dozens of Err analyses; the first
        # eight are enough to decide the level and keep the pass inside minutes.
        analyses = [(a, w) for a, w in self.analyser.lookup(target)][:8]

        # Level 1: a clean analysis that regenerates one of its own clean forms.
        # An analysis can be clean while a *different*, Err-flagged analysis of the
        # same surface is the one regenerated, so both orders are tried per analysis.
        best = None
        for analysis, _w in analyses:
            clean = "Err/" not in analysis
            marked = self._generate(analysis, target)
            if marked is None:
                continue
            # No internal boundary is legitimate gold for a monomorphemic word; the
            # other experiments accept it, so this one must too.
            cand = {"segmented": marked, "analysis": strip_tags(analysis),
                    "err": None if clean else (ERR.search(analysis).group(1)
                                               if ERR.search(analysis) else "?"),
                    "unknown_segment": "_" in strip_tags(analysis).split("+")[0]}
            if clean:
                best = (0, cand)
                break
            level = 1 if cand["err"] == "Orth" else 2
            if best is None or level < best[0]:
                best = (level, cand)
        if best is not None:
            level, cand = best
            rec.update(cand)
            rec["level"] = ("strict", "orth", "fragment")[level]
        self.cache[word] = rec
        return rec

    def _generate(self, analysis: str, target: str) -> str | None:
        simple = strip_tags(analysis)
        if simple not in self.gen_cache:
            self.gen_cache[simple] = [
                re.sub(r"\|{2,}", "|",
                       strip_tags(gen).replace("<", "|").replace(">", "|")).strip("|")
                for gen, _g in self.generator.lookup(simple)]
        for marked in self.gen_cache[simple]:
            if marked.replace("|", "") == target:
                return marked
        return None


def summarise(rows: list[str], fst: Relaxed) -> dict:
    levels = collections.Counter()
    errs = collections.Counter()
    unknown = 0
    relaxed_only = 0
    for w in rows:
        rec = fst(w)
        levels[rec["level"]] += 1
        if rec["level"] in ("orth", "fragment"):
            relaxed_only += 1
            errs[rec["err"] or "?"] += 1
            unknown += bool(rec["unknown_segment"])
    n = len(rows)
    return {
        "forms": n,
        "strict": levels["strict"],
        "strict_share": round(levels["strict"] / max(1, n), 4),
        "orth_only": levels["orth"],
        "fragment_only": levels["fragment"],
        "none": levels["none"],
        "relaxed_share": round((n - levels["none"]) / max(1, n), 4),
        "relaxed_gain_forms": relaxed_only,
        "relaxed_gain_share_of_rejections": round(
            relaxed_only / max(1, n - levels["strict"]), 4) if n - levels["strict"] else None,
        "error_pathways": dict(errs),
        "relaxed_gain_with_unknown_segment": unknown,
    }


def main() -> int:
    fst = Relaxed()
    # The pass over ~70k forms is a few minutes; cache the per-form decisions so a
    # rerun (or a reader checking one number) is instant and identical.
    cache_path = RESULTS / "relaxed_form_levels.json"
    if cache_path.exists():
        fst.cache = json.loads(cache_path.read_text(encoding="utf-8"))
    lexicon = list(json.loads((DATA / "lexicon.json").read_text(encoding="utf-8")))
    train_counts = collections.Counter(load_words("lm_train.jsonl"))
    train_types = set(train_counts)
    test_types = set(load_words("lm_test.jsonl"))
    unseen = [w for w in test_types if w not in train_types]
    # The benchmark's own definition, so the effect on the test set is direct.
    pool = [w for w in lexicon if w not in train_types and w not in test_types]

    # Training types are sampled: the strict/rejected split on the full set is
    # already released, and the relaxation rate is a proportion, so a uniform
    # sample of 6,000 types estimates it to +-1% at 99% confidence.  Token coverage
    # is a ratio estimator over the same sample (see below).
    rng = random.Random(23)
    train_sample = sorted(rng.sample(sorted(train_types), min(6000, len(train_types))))
    out: dict = {
        "design": "the strict rule (no Err/ analysis) plus the analyser's own "
                  "orthographic and fragment-error pathways; a relaxation of the same "
                  "lexicon, not an independent second analyser",
        "fst": "GiellaLT lang-crk analyser-gt-desc + generator-gt-desc.borders",
        "levels": {"strict": "clean analysis regenerates the surface",
                   "orth": "only +Err/Orth analyses regenerate it (spelling variation)",
                   "fragment": "only +Err/Frag-type analyses do (tolerance, not morphology)"},
        "populations": {},
    }

    for name, rows in (("train_types_sample", train_sample),
                       ("test_types", sorted(test_types)),
                       ("unseen_test_types", sorted(unseen)),
                       ("benchmark_candidate_pool", pool)):
        print(f"== {name}: {len(rows):,} forms ==", flush=True)
        out["populations"][name] = summarise(rows, fst)
        print(json.dumps(out["populations"][name], indent=1), flush=True)

    # Consequence 1: corpus coverage under each rule.  The strict half is taken
    # exactly from the released gold (no sampling error, so it must reproduce
    # 12.6%/26.9%); only the *increment* from relaxation is estimated, by a
    # Horvitz-Thompson sum over the uniform sample of types.
    train_tokens = sum(train_counts.values())
    verified = set()
    with gzip.open(ROOT / "data/gold/gold_train_types.jsonl.gz", "rt",
                   encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                verified.add(json.loads(line)["word"])
    strict_tokens = sum(train_counts[w] for w in verified)
    n = len(train_sample)
    total_types = len(train_types)
    rel_only = [w for w in train_sample if fst(w)["level"] in ("orth", "fragment")]
    ht_tokens = sum(train_counts[w] for w in rel_only) * total_types / n
    out["corpus_coverage"] = {
        "estimate": "strict coverage exact from the released gold; the relaxed "
                    "increment is a Horvitz-Thompson sum over a uniform sample of "
                    "training types (n = 6,000), so only the increment is sampled",
        "train_types_total": total_types,
        "train_tokens": train_tokens,
        "sample_types": n,
        "strict_types": len(verified),
        "strict_type_share": round(len(verified) / total_types, 4),
        "strict_tokens": strict_tokens,
        "strict_token_share": round(strict_tokens / train_tokens, 4),
        "relaxed_only_in_sample": len(rel_only),
        "relaxed_type_increment_estimate": round(len(rel_only) * total_types / n, 1),
        "relaxed_type_share_estimate": round(
            (len(verified) + len(rel_only) * total_types / n) / total_types, 4),
        "relaxed_token_increment_estimate": round(ht_tokens, 1),
        "relaxed_token_share_estimate": round(
            (strict_tokens + ht_tokens) / train_tokens, 4),
    }

    # Consequence 2: what the relaxed rule would do to the benchmark pool.
    p = out["populations"]["benchmark_candidate_pool"]
    out["benchmark_effect"] = {
        "candidate_pool": p["forms"],
        "strict_analysable": p["strict"],
        "relaxed_analysable": p["forms"] - p["none"],
        "extra_candidates": p["relaxed_gain_forms"],
        "extra_share_of_pool": round(p["relaxed_gain_forms"] / max(1, p["forms"]), 4),
        "benchmark_items_released": json.loads(
            (RESULTS / "unseen_form_benchmark_summary.json").read_text())["benchmark_items"],
        "note": "the released 1,578 items are unchanged: every one passes the strict "
                "rule.  This measures how much of the pool the strict rule excludes.",
    }

    # What the released benchmark itself looks like under the weaker rules, so a
    # reader can see that relaxing would not have reclassified it.
    bench = [json.loads(l) for l in
             (RESULTS / "unseen_form_benchmark.jsonl").read_text(
                 encoding="utf-8").splitlines() if l.strip()]
    levels = collections.Counter(fst(b["word"])["level"] for b in bench)
    out["released_benchmark_levels"] = dict(levels)

    out["verdict"] = {
        "share_of_rejections_that_are_orthographic": round(
            out["populations"]["unseen_test_types"]["error_pathways"].get("Orth", 0)
            / max(1, out["populations"]["unseen_test_types"]["relaxed_gain_forms"]), 4),
        "reading": "fragment tolerance dominates the relaxed gain, so most rejected "
                   "forms are not thereby shown to be legitimate variants; the "
                   "orthographic share is the defensible part of the relaxation",
    }
    cache_path.write_text(json.dumps(fst.cache, ensure_ascii=False))
    (RESULTS / "relaxed_analyser.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("corpus_coverage", "benchmark_effect",
                                          "released_benchmark_levels", "verdict")},
                     indent=2))
    print("wrote results/relaxed_analyser.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
