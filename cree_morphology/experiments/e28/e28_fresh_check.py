"""Paired fresh-seed check for the only literal success-rule flag (B5)."""
import json, statistics
from pathlib import Path
import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parents[3] / "results/e28_lm"
SEEDS = range(10, 20)

def series(arm, key):
    out = []
    for s in SEEDS:
        d = json.loads((RES / f"{arm}_s{s}.json").read_text())
        out.append(d["text"][key])
    return out

out = {}
for key in ("bpc_all", "bpc_unseen"):
    a, b = series("paradigm", key), series("bpe", key)
    d = np.array(a) - np.array(b)
    t, p = stats.ttest_rel(a, b)
    out[key] = {"paradigm_mean": round(statistics.fmean(a), 4),
                "bpe_mean": round(statistics.fmean(b), 4),
                "delta": round(float(d.mean()), 4),
                "t": round(float(t), 3), "p": round(float(p), 5),
                "n": len(a)}
out["seeds"] = list(SEEDS)
Path(__file__).resolve().parents[3].joinpath("results/e28_fresh_paradigm.json").write_text(
    json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
