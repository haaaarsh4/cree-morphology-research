"""Rescore the saved E28 tokenizers with the correct independent/lineage split."""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from cree_morphology.experiments.e28.e28_tok import load_payload, segment  # noqa: E402
from cree_morphology.evaluation.eval_human_key import bootstrap_ci, score  # noqa: E402
from cree_morphology.evaluation.eval_human_key_analyses import load_rows  # noqa: E402

RES = ROOT / "results"
LINEAGE = {"OKIMASIS_TEXT", "OKIMASIS_WORKBOOK", "SNOEK2014",
           "HARRIGAN2017", "SCHMIRLER2020", "ARPPE2019"}


def metrics(pred, primary):
    s = score(pred, primary)
    s.update(bootstrap_ci(pred, primary))
    return s


def main() -> int:
    payloads = {p.stem: load_payload(p) for p in
                sorted((RES / "e28_tokenizers").glob("*.json"))}
    blob = json.loads((RES / "e28_intrinsic.json").read_text(encoding="utf-8"))
    primary, _variants, groups = load_rows()
    words = sorted(primary)
    dev = sorted(random.Random(23).sample(words, 100))
    dev_set = set(dev)
    test = [w for w in words if w not in dev_set]
    lineage = {w for w in words if all(s in LINEAGE for row in groups[w]
                                      for s in row["source_id"].split(";"))}
    independent = [w for w in test if w not in lineage]
    lin_test = [w for w in test if w in lineage]
    key2, _v2, _g2 = load_rows(ROOT / "data/human_key/cree_splits_v2.csv")
    v2words = sorted(key2)
    v2test = [w for w in v2words
              if w not in set(random.Random(23).sample(v2words, 100))]

    for name, p in payloads.items():
        cache = {}

        def pred(ws):
            out = {}
            for w in ws:
                if w not in cache:
                    cache[w] = segment(w, p)
                out[w] = cache[w]
            return out
        active = len({x for w in list(payloads)[:0] for x in []})
        entry = blob["arms"][name]
        entry["dev"] = metrics(pred(dev), {w: primary[w] for w in dev})
        entry["test"] = metrics(pred(test), {w: primary[w] for w in test})
        entry["test_independent"] = metrics(pred(independent),
                                            {w: primary[w] for w in independent})
        entry["test_lineage"] = metrics(pred(lin_test),
                                        {w: primary[w] for w in lin_test})
        entry["v2_test"] = metrics(pred(v2test), {w: key2[w] for w in v2test})
        entry["fertility_test"] = round(
            sum(len(segment(w, p)) for w in test) / len(test), 4)
        blob["arms"][name] = entry
        print(f"{name:18s} test {entry['test']['f1']:.4f} n={entry['test']['words']} "
              f"indep {entry['test_independent']['f1']:.4f} "
              f"n={entry['test_independent']['words']} "
              f"lineage {entry['test_lineage']['f1']:.4f} "
              f"n={entry['test_lineage']['words']}")
    (RES / "e28_intrinsic.json").write_text(
        json.dumps(blob, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
