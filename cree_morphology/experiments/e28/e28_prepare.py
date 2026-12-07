"""Cache one arm's word -> pieces map for every word the LM will see.

    python cree_morphology/experiments/e28/e28_prepare.py --arm bpe

The cache removes repeated Viterbi/DP work from the 10-seed LM runs; it does
not change any segmentation.  B4 still samples per occurrence at training time.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e28.e28_tok import load_payload, segment  # noqa: E402

CLEAN = re.compile(r"[^a-zA-ZâêîôûÂÊÎÔÛāēīōū'\-]")
OUT = ROOT / "results" / "e28_cache"


def words_of(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for raw in json.loads(line)["text"].split():
                w = CLEAN.sub("", raw).lower()
                if len(w) > 1:
                    yield w


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    payload = load_payload(ROOT / "results/e28_tokenizers" / f"{args.arm}.json")
    words = set(words_of(ROOT / "data/lm_train.jsonl"))
    words |= set(words_of(ROOT / "data/lm_test.jsonl"))
    words |= {json.loads(line)["word"] for line in
              (ROOT / "data/gold/gold_heldout_benchmark.jsonl").open(encoding="utf-8")
              if line.strip()}
    t0 = time.time()
    cache = {}
    for i, w in enumerate(words):
        cache[w] = segment(w, payload)
        if (i + 1) % 50000 == 0:
            print(f"  {i + 1}/{len(words)} {time.time() - t0:.0f}s", flush=True)
    with (OUT / f"{args.arm}.pkl").open("wb") as fh:
        pickle.dump(cache, fh, protocol=4)
    print(f"{args.arm}: {len(cache)} words in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
