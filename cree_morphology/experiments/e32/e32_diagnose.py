"""E32: diagnosis of E31, read-only.  No training, no new model, no inference.

    python cree_morphology/experiments/e32/e32_diagnose.py

Reads only artefacts that already exist:

* `results/e31_run/*.json` - 210 runs, each carrying per-document `nll`/`chars`
  for the document-disjoint test set and per-word BPC for `recomb`/`stemhold`;
* the frozen tokenizer payloads, through `e31_lib.Tok`, for fertility and
  sequence length;
* `data/lm_train.jsonl` / `data/lm_test.jsonl`, for the seen/unseen split.

It writes `results/e32_diagnosis.json` and a generated `docs/E32_DIAGNOSIS.md`.

**What cannot be computed here, and is not faked.** E31 stored per-document NLL
but not per-word NLL on the document-disjoint test set, and it saved no model
weights. A per-word split (seen vs unseen, short vs long) on that set therefore
cannot be recovered from the stored results; the primary strata below are
document-level, computed from *document* properties (share of tokens whose type
never occurs in train, mean word length), and the per-word split is available
only on `recomb`/`stemhold`, where E31 stored per-item BPC. `per_word_test`
records this as NOT_AVAILABLE with the reason. E32's own runs store per-word NLL
so the gap closes for its arms.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402

RES = ROOT / "results"
RUNS = RES / "e31_run"
DOC = ROOT / "docs" / "E32_DIAGNOSIS.md"
OUT = RES / "e32_diagnosis.json"
SAMPLE, SAMPLE_SEED = 5_000, 0
ALPHA_FAMILY = 0.05
# E31's run JSONs store -log p in nats (F.cross_entropy); the report converts
# once.  Every BPC printed here is bits, so the conversion happens here too.
LOG2E = 1.4426950408889634


def load_runs() -> dict[tuple[str, int, str], dict]:
    """Every E31 run, keyed by (arm, seed, stream)."""
    runs = {}
    for p in sorted(RUNS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        runs[(d["arm"], d["seed"], d["stream"])] = d
    return runs


def train_types() -> set[str]:
    types: set[str] = set()
    with (L.DATA / "lm_train.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                types.update(L.words_of(json.loads(line)["text"]))
    return types


def fertility_and_length(arms) -> dict:
    """pieces/word, units/sentence, the >128 share - from payloads, no runs."""
    sents = L.streams()["grid"]
    sample = random.Random(SAMPLE_SEED).sample(sents, min(SAMPLE, len(sents)))
    rows = {}
    for arm in arms:
        tok = L.Tok(arm)
        pieces = units = over = words = 0
        lens = []
        for words_ in sample:
            n_units = 0
            for w in words_:
                k = len(tok.pieces(w))
                pieces += k
                n_units += k + 1          # + the <space> unit
                words += 1
            # BOS + EOS are not predicted targets
            n_units = n_units
            lens.append(n_units)
            units += n_units
            over += int(n_units > 128)
        lens.sort()
        rows[arm] = {
            "pieces_per_word": round(pieces / max(1, words), 4),
            "units_per_sentence_mean": round(units / len(sample), 2),
            "units_per_sentence_p50": lens[len(lens) // 2],
            "units_per_sentence_p95": lens[int(0.95 * (len(lens) - 1))],
            "sentences_over_128_units": round(over / len(sample), 4),
            "sentences_sampled": len(sample),
        }
    return rows


def doc_properties(test_docs, seen: set[str]) -> dict[str, dict]:
    """One row per *document*: E31's test list is sentence-level, so join it."""
    by: dict[str, dict] = {}
    for d in test_docs:
        e = by.setdefault(d["doc_id"], {"tokens": 0, "chars": 0, "unseen": 0})
        for w in d["words"]:
            e["tokens"] += 1
            e["chars"] += len(w)
            e["unseen"] += int(w not in seen)
    out = {}
    for doc_id, e in by.items():
        out[doc_id] = {
            "doc_id": doc_id,
            "tokens": e["tokens"],
            "chars": e["chars"],
            "unseen_token_rate": e["unseen"] / max(1, e["tokens"]),
            "mean_word_len": e["chars"] / max(1, e["tokens"]),
        }
    return out


def strata(props: dict[str, dict]) -> dict[str, list[str]]:
    """Two splits, each at the median of the 69 test documents."""
    ids = sorted(props)
    unf = sorted(props[i]["unseen_token_rate"] for i in ids)
    mlen = sorted(props[i]["mean_word_len"] for i in ids)
    cut_u, cut_l = unf[len(unf) // 2], mlen[len(mlen) // 2]
    return {"seen_heavy": [i for i in ids if props[i]["unseen_token_rate"] <= cut_u],
            "unseen_heavy": [i for i in ids if props[i]["unseen_token_rate"] > cut_u],
            "short_words": [i for i in ids if props[i]["mean_word_len"] <= cut_l],
            "long_words": [i for i in ids if props[i]["mean_word_len"] > cut_l],
            "all": ids,
            "_cuts": {"unseen_token_rate": round(cut_u, 4),
                      "mean_word_len": round(cut_l, 4)}}


def bpc_on(runs, arm: str, seed: int, ids: set,
           stream: str = "grid") -> tuple[float, int, int] | None:
    rec = runs.get((arm, seed, stream))
    if not rec:
        return None
    items = [x for x in rec["doc_items"] if x["doc_id"] in ids]
    if not items:
        return None
    nll = sum(x["nll"] for x in items)
    chars = sum(x["chars"] for x in items)
    return (nll * LOG2E / chars, nll, chars)


def doc_strata_bpc(runs, arms, groups, idsets) -> dict:
    seeds = sorted({s for (a, s, st) in runs if st == "grid" and a == arms[0]})
    out: dict[str, dict] = {}
    for gname, ids in idsets.items():
        out[gname] = {}
        for arm in arms:
            vals = []
            for s in seeds:
                r = bpc_on(runs, arm, s, ids)
                if r:
                    vals.append(r[0])
            out[gname][arm] = round(statistics.mean(vals), 4) if vals else None
    return out


def deltas(table: dict, arms) -> dict:
    out = {}
    for g, row in table.items():
        base = row.get("bpe")
        out[g] = {a: (None if (row.get(a) is None or base is None)
                       else round(row[a] - base, 4)) for a in arms}
    return out


def item_strata(runs, arms, key: str) -> dict:
    """Per-word BPC on recomb/stemhold, split by word length (median)."""
    per_arm: dict[str, dict[str, float]] = {}
    for arm in arms:
        acc: dict[str, list[float]] = {}
        for (a, _s, st), rec in runs.items():
            if a != arm or st != key:
                continue
            for w, v in (rec.get(f"{key}_per_item") or {}).items():
                if v is not None:
                    acc.setdefault(w, []).append(v * LOG2E)
        per_arm[arm] = {w: statistics.mean(v) for w, v in acc.items()}
    words = sorted(set().union(*[set(v) for v in per_arm.values()]))
    lens = sorted(len(w) for w in words)
    cut = lens[len(lens) // 2]
    groups = {"short": [w for w in words if len(w) <= cut],
              "long": [w for w in words if len(w) > cut],
              "all": words}
    table = {}
    for g, ws in groups.items():
        table[g] = {a: round(statistics.mean(per_arm[a][w] for w in ws
                                             if w in per_arm[a]), 4) for a in arms}
    return {"cut_chars": cut, "words": len(words), "bpc": table,
            "delta": deltas(table, arms)}


def power(runs, arms, ids, m_family: int) -> dict:
    """Paired-seed SD on E31's own C1, and the 80 %-power MDE at Holm's alpha.

    MDE = (t_{1-a/2,9} + t_{0.8,9}) * sd / sqrt(10), a = 0.05/m.  This is a
    two-sided design calculation, not a result: it says what effect the E32
    design can be expected to detect, and therefore what its floor must be.
    """
    try:
        from scipy.stats import t as tdist
    except Exception:                                     # pragma: no cover
        tdist = None
    seeds = sorted({s for (a, s, st) in runs if st == "grid" and a == "bpe"})
    base = {s: bpc_on(runs, "bpe", s, ids)[0] for s in seeds
            if bpc_on(runs, "bpe", s, ids)}
    rows = {}
    for arm in arms:
        if arm == "bpe":
            continue
        diffs = []
        for s in seeds:
            r = bpc_on(runs, arm, s, ids)
            if r and s in base:
                diffs.append(r[0] - base[s])
        if len(diffs) < 2:
            continue
        sd = statistics.stdev(diffs)
        n = len(diffs)
        alpha = ALPHA_FAMILY / m_family
        if tdist is not None:
            crit = float(tdist.ppf(1 - alpha / 2, n - 1)
                         + tdist.ppf(0.80, n - 1))
        else:                                             # normal approximation
            crit = 2.807 + 0.8416
        rows[arm] = {
            "n": n,
            "mean_delta_e31": round(statistics.mean(diffs), 4),
            "sd_paired": round(sd, 4),
            "mde80": round(crit * sd / math.sqrt(n), 4),
            "alpha_per_test": round(alpha, 5),
        }
    return {"family_m": m_family, "rows": rows}


def main() -> int:
    runs = load_runs()
    arms = sorted({a for (a, _s, st) in runs if st == "grid"})
    seeds = sorted({s for (_a, s, st) in runs if st == "grid"})
    print(f"{len(runs)} E31 runs, arms {arms}, seeds {seeds}")

    fl = fertility_and_length(arms)
    seen = train_types()
    docs = L.build_docsplit()["test"]
    props = doc_properties(docs, seen)
    groups = strata(props)
    cuts = groups.pop("_cuts")
    idsets = {g: set(ds) for g, ds in groups.items()}
    table = doc_strata_bpc(runs, arms, groups, idsets)
    dtab = deltas(table, arms)
    all_ids = set(props)
    pw = power(runs, arms, all_ids, m_family=10)

    recomb = item_strata(runs, arms, "recomb")
    stemhold = item_strata(runs, arms, "stemhold")

    diag = {
        "source": "results/e31_run/*.json (210 runs), frozen payloads, data/",
        "seeds": seeds,
        "arms": arms,
        "fertility_and_length": fl,
        "strata_cuts": cuts,
        "strata_docs": {g: len(v) for g, v in idsets.items()},
        "doc_bpc": table,
        "doc_delta_vs_bpe": dtab,
        "doc_bpc_note": "10-seed mean of per-seed BPC over the documents in the "
                        "stratum; each arm divides by its own characters.",
        "per_word_test": {
            "status": "NOT_AVAILABLE",
            "why": "E31 stored per-document nll/chars only, and no checkpoints; "
                   "a per-word split of the document-disjoint test set would "
                   "require new inference, which this diagnosis may not run.",
            "closes_in": "E32 runs store per-word nll (results/e32_run/*.json).",
        },
        "recomb_per_word": recomb,
        "stemhold_per_word": stemhold,
        "power": pw,
    }
    OUT.write_text(json.dumps(diag, indent=1) + "\n", encoding="utf-8")
    DOC.parent.mkdir(exist_ok=True)
    DOC.write_text(render(diag), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} and {DOC.relative_to(ROOT)}")
    return 0


def fmt(x, nd=4):
    return "—" if x is None else f"{x:+.{nd}f}"


def render(d: dict) -> str:
    arms = d["arms"]
    L_ = ["# E32 — diagnosis of E31, from existing results only", "",
          "Generated by `cree_morphology/experiments/e32/e32_diagnose.py` from `results/e31_run/*.json`, the",
          "frozen tokenizers and `data/`; no training, no inference, no new number.",
          "All E31 figures are bits/char on E31's document-disjoint test set;",
          "Δ = arm − `bpe`, so **negative is better**.", "",
          "## Fertility and sequence length (5,000 sampled training sentences)",
          "", "| arm | pieces/word | units/sentence | p50 | p95 | > 128 units |",
          "|---|---:|---:|---:|---:|---:|"]
    for a in arms:
        r = d["fertility_and_length"][a]
        L_.append(f"| {a} | {r['pieces_per_word']:.4f} | "
                  f"{r['units_per_sentence_mean']:.2f} | "
                  f"{r['units_per_sentence_p50']} | "
                  f"{r['units_per_sentence_p95']} | "
                  f"{r['sentences_over_128_units']*100:.1f} % |")
    L_ += ["", f"Strata cuts: unseen-token rate ≤ {d['strata_cuts']['unseen_token_rate']}, "
          f"mean word length ≤ {d['strata_cuts']['mean_word_len']} characters.",
          "", "## Document-level BPC by stratum (bits/char, 10-seed mean)", "",
          "Stratification is a property of each test *document*: the share of its",
          "tokens whose word type never occurs in training, and its mean word",
          "length. This is a document-level proxy — see the gap note below.", "",
          "| stratum | docs | " + " | ".join(arms) + " |",
          "|---|---:|" + "---:|" * len(arms)]
    for g in ("all", "seen_heavy", "unseen_heavy", "short_words", "long_words"):
        row = d["doc_bpc"][g]
        L_.append(f"| {g} | {d['strata_docs'][g]} | "
                  + " | ".join(f"{row[a]:.4f}" if row[a] is not None else "—"
                               for a in arms) + " |")
    L_ += ["", "### Δ vs BPE by stratum", "",
          "| stratum | " + " | ".join(a for a in arms if a != "bpe") + " |",
          "|---|" + "---:|" * (len(arms) - 1)]
    for g in ("all", "seen_heavy", "unseen_heavy", "short_words", "long_words"):
        L_.append(f"| {g} | " + " | ".join(
            fmt(d["doc_delta_vs_bpe"][g][a]) for a in arms if a != "bpe") + " |")
    L_ += ["", "## Per-word BPC on `recomb` and `stemhold` (unseen words)",
          "", "E31 stored per-item BPC on these two streams, so a word-level split",
          "is available here. Cut at the median word length.",
          ""]
    for key, name in (("recomb_per_word", "recomb (held-out combinations)"),
                      ("stemhold_per_word", "stemhold (held-out stems)")):
        x = d[key]
        L_ += [f"**{name}** — {x['words']} words, length cut "
               f"{x['cut_chars']} characters.", "",
               "| group | " + " | ".join(arms) + " |",
               "|---|" + "---:|" * len(arms)]
        for g in ("all", "short", "long"):
            L_.append(f"| {g} | " + " | ".join(
                f"{x['bpc'][g][a]:.4f}" for a in arms) + " |")
        L_ += ["", "Δ vs BPE:", "",
               "| group | " + " | ".join(a for a in arms if a != "bpe") + " |",
               "|---|" + "---:|" * (len(arms) - 1)]
        for g in ("all", "short", "long"):
            L_.append(f"| {g} | " + " | ".join(
                fmt(x["delta"][g][a]) for a in arms if a != "bpe") + " |")
        L_.append("")
    L_ += ["## The gap this diagnosis cannot close", "",
           f"**Per-word split of the main test set: {d['per_word_test']['status']}.**",
           d["per_word_test"]["why"], d["per_word_test"]["closes_in"], "",
           "## Power, from E31's own seed spread", "",
           "MDE at 80 % power, two-sided, with Holm's per-test alpha "
           f"(`m = {d['power']['family_m']}`): "
           "`(t(1-a/2,9) + t(0.8,9)) * sd / sqrt(10)`, sd = the paired seed",
           "difference E31 actually produced. This sets E32's floor; it is a",
           "design calculation, not a result.", "",
           "| arm | n | mean Δ in E31 | sd | MDE (80 %) |",
           "|---|---:|---:|---:|---:|"]
    for a, r in d["power"]["rows"].items():
        L_.append(f"| {a} | {r['n']} | {r['mean_delta_e31']:+.4f} | "
                  f"{r['sd_paired']:.4f} | {r['mde80']:.4f} |")
    L_ += ["", "## Where BPE wins, where the morphology arms win or tie", ""]
    for a in arms:
        if a == "bpe":
            continue
        wins = [g for g in ("seen_heavy", "unseen_heavy", "short_words", "long_words")
                if d["doc_delta_vs_bpe"][g][a] is not None
                and d["doc_delta_vs_bpe"][g][a] < 0]
        loses = [g for g in ("seen_heavy", "unseen_heavy", "short_words", "long_words")
                 if d["doc_delta_vs_bpe"][g][a] is not None
                 and d["doc_delta_vs_bpe"][g][a] > 0]
        L_.append(f"- **{a}**: better than BPE in {len(wins)}/4 strata "
                  f"({', '.join(wins) or 'none'}); worse in {len(loses)}/4 "
                  f"({', '.join(loses) or 'none'}).")
    L_.append("")
    return "\n".join(L_)


if __name__ == "__main__":
    raise SystemExit(main())
