"""Build the in-context evaluation pool for unseen forms.

For each benchmark form we need a *real* held-out sentence with a slot we can
replace by a word of the same part of speech. The slot's original word must be a
training word, so the same sentence gives a matched seen-word control.

The FST supplies the POS: GiellaLT analyses are `lemma+POS+features...`, so the
second `+`-delimited field is the POS (`N`, `V`, `Ipc`, `Pron`, ...). Substitution
is POS-matched only; agreement and semantics are not controlled, which is stated
as a limitation wherever the number is used.

Writes `results/context_pool.json.gz`:

    {"sentences": [[word, ...], ...],
     "slots": [{"pos": "N", "sent": 12, "idx": 4, "word": "maskwa", ...}, ...]}
"""
from __future__ import annotations

import collections
import gzip
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cree_morphology.common.fst_index import DATA, RESULTS, FSTIndex, pos_of, words_of  # noqa: E402

_N: FSTIndex | None = None


def _init() -> None:
    global _N
    _N = FSTIndex()


def _run(chunk: list[str]) -> list[dict | None]:
    assert _N is not None
    return [_N.analyse(w) for w in chunk]


def analyse_many(words: list[str], workers: int = 8) -> dict[str, dict | None]:
    n = max(1, min(workers, len(words) or 1))
    size = (len(words) + n - 1) // n
    chunks = [words[i * size:(i + 1) * size] for i in range(n)]
    with mp.Pool(n, initializer=_init) as pool:
        parts = pool.map(_run, chunks)
    out = {}
    for chunk, part in zip(chunks, parts):
        out.update(zip(chunk, part))
    return out


def main() -> int:
    train_types = set()
    with (DATA / "lm_train.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            train_types.update(words_of(json.loads(line)["text"]))
    sentences = []
    with (DATA / "lm_test.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            s = words_of(json.loads(line)["text"])
            if s:
                sentences.append(s)

    types = sorted({w for s in sentences for w in s})
    print(f"{len(sentences):,} sentences, {len(types):,} types to analyse", flush=True)
    gold = analyse_many(types)

    slots = []
    for si, sent in enumerate(sentences):
        for i, w in enumerate(sent):
            g = gold.get(w)
            if not g or w not in train_types:
                continue  # control word must be a training word
            slots.append({"pos": pos_of(g["analysis"]), "sent": si, "idx": i,
                          "word": w, "analysis": g["analysis"]})
    pos_counts = collections.Counter(s["pos"] for s in slots)

    out = {"sentences": sentences, "slots": slots,
           "pos_slot_counts": dict(pos_counts.most_common())}
    with gzip.open(RESULTS / "context_pool.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)

    # Coverage check against the benchmark's POS distribution.
    bench = [json.loads(l) for l in
             (RESULTS / "unseen_form_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    bench_pos = collections.Counter(pos_of(b["analysis"]) for b in bench)
    covered = sum(c for p, c in bench_pos.items() if pos_counts.get(p, 0) >= 1)
    print(json.dumps({"slots": len(slots), "pos_types": len(pos_counts),
                      "pos_slot_counts": dict(pos_counts.most_common()),
                      "benchmark_pos": dict(bench_pos.most_common()),
                      "benchmark_items_with_a_pos_match": covered,
                      "benchmark_items": len(bench)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
