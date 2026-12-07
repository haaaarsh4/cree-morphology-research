"""E29: run the frozen programme: tuning sweep, grid, Question B, low data.

    python cree_morphology/experiments/e29/e29_program.py --gpus 1,2 --workers 1

Every job is one ``cree_morphology/experiments/e29/e29_run.py`` invocation writing
``results/e29_run/<arm>_s<seed>_<stream>[_lam<λ>].json``.  Existing files are
skipped, so the programme is resumable: stop it, restart it, nothing is redone.

Order (prereg §8-§10):
1. **λ sweep** - ``e29_r5``, r = 5, seed 0, λ ∈ {0.01, 0.03, 0.1}, scored on the
   dev carve-out only (bits/char).  The minimum is frozen into
   ``results/e29_lambda.json`` and used for every chunk-arm job afterwards.
2. **grid** - bpe, morfessor, e29_r5, char × seeds 0-9, stream ``grid``.
3. **Question B** - bpe, morfessor, e29_r5 × seeds 0-9 × streams
   ``recomb`` and ``stemhold`` (B1/B2 use the first, C2 the second).
4. **low data** - bpe, morfessor, e29_r5, char × {100k, 300k, 1m} × seeds 0-2.

The scaling block (20M/100M) is **not** in this list: it is gated on C1 passing
in full at 2M (prereg §10) and cannot be launched before that is known.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
RUNS = RES / "e29_run"
LOGS = ROOT / "logs"
PY = sys.executable

GRID_ARMS = ("bpe", "morfessor", "e29_r5", "char")
B_ARMS = ("bpe", "morfessor", "e29_r5")
LOW_ARMS = ("bpe", "morfessor", "e29_r5", "char")
RNN_ARMS = ("lstm", "gru")
STREAMS_B = ("recomb", "stemhold")
SIZES = ("low100k", "low300k", "low1m")
SEEDS = range(10)
FRESH_SEEDS = range(10, 20)      # Held back from every tuning and design step.
LAMBDAS = (0.01, 0.03, 0.1)
LADDER_ARMS = ("bpe", "morfessor", "e29_r5", "char")
LADDER_OUT = RES / "e29_run_ladder"


def tag(arm: str, seed: int, stream: str, lam: float | None) -> str:
    base = f"{arm}_s{seed}_{stream}"
    return base + (f"_lam{lam:g}" if lam is not None else "")


def job(arm, seed, stream, lam=None, gpu=0, ladder=False) -> dict:
    return {"arm": arm, "seed": seed, "stream": stream, "lam": lam,
            "gpu": gpu, "ladder": ladder}


def path_of(j: dict) -> Path:
    base = LADDER_OUT if j.get("ladder") else RUNS
    return base / f"{tag(j['arm'], j['seed'], j['stream'], j['lam'])}.json"


def run_job(j: dict) -> dict:
    out = path_of(j)
    if out.exists():
        return {"job": j, "status": "skipped"}
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"e29_{tag(j['arm'], j['seed'], j['stream'], j['lam'])}.log"
    cmd = [PY, "-W", "ignore", "-u", str(ROOT / "cree_morphology" / "experiments" / "e29" / "e29_run.py"),
           "--arm", j["arm"], "--seed", str(j["seed"]), "--stream", j["stream"],
           "--device", f"cuda:{j['gpu']}", "--out", str(out.parent)]
    if j["lam"] is not None:
        cmd += ["--lam", f"{j['lam']:g}"]
    if j.get("ladder"):
        cmd += ["--ladder"]
    t0 = time.time()
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    return {"job": j, "status": "ok" if rc == 0 else f"exit {rc}",
            "seconds": round(time.time() - t0, 1), "log": str(log)}


def execute(jobs: list[dict], gpus: list[int], workers: int, status_path: Path,
            label: str) -> list[dict]:
    """Run `jobs` on a pool pinned round-robin to `gpus`; resumable."""
    for i, j in enumerate(jobs):
        j["gpu"] = gpus[i % len(gpus)]
    todo = [j for j in jobs if not path_of(j).exists()]
    print(f"[{label}] {len(jobs)} jobs, {len(todo)} to run, "
          f"{len(jobs) - len(todo)} already done", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=max(1, workers * len(gpus))) as pool:
        for r in pool.map(run_job, todo):
            results.append(r)
            status_path.write_text(
                json.dumps({"label": label, "done": len(results),
                            "total": len(todo), "last": r,
                            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                time.gmtime())}, indent=1) + "\n",
                encoding="utf-8")
            print(f"  [{label}] {r['status']}: {r['job']['arm']} "
                  f"s{r['job']['seed']} {r['job']['stream']} "
                  f"{r.get('seconds', '')}s", flush=True)
    return results


def pick_lambda(tune_jobs: list[dict]) -> tuple[float, dict]:
    """Freeze λ = argmin dev bits/char, exactly as prereg §8 says."""
    scores = {}
    for j in tune_jobs:
        d = json.loads(path_of(j).read_text(encoding="utf-8"))
        if d.get("dev_bpc") is not None:
            scores[j["lam"]] = d["dev_bpc"]
    if not scores:
        raise SystemExit("tuning sweep produced no dev scores")
    best = min(scores, key=lambda k: scores[k])
    payload = {"selected_lambda": best, "dev_bpc": scores,
               "rule": "argmin dev bits/char at r=5, seed 0; frozen for all seeds",
               "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (RES / "e29_lambda.json").write_text(json.dumps(payload, indent=1) + "\n",
                                         encoding="utf-8")
    return best, payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="1,2")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--phases", default="tune,grid,b,low")
    ap.add_argument("--status", default=str(RES / "e29_program_status.json"),
                    help="status file, so two programmes can run side by side")
    args = ap.parse_args()

    gpus = [int(g) for g in args.gpus.split(",") if g.strip() != ""]
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    RUNS.mkdir(parents=True, exist_ok=True)
    status = Path(args.status)
    started = time.time()

    lam = None
    if "tune" in phases:
        tune = [job("e29_r5", 0, "grid", l) for l in LAMBDAS]
        execute(tune, gpus, args.workers, status, "tune")
        lam, payload = pick_lambda(tune)
        print(f"[tune] λ = {lam} ({payload['dev_bpc']})", flush=True)
    lam_file = RES / "e29_lambda.json"
    if lam is None and lam_file.exists():
        lam = json.loads(lam_file.read_text(encoding="utf-8"))["selected_lambda"]
    if lam is None:
        raise SystemExit("no λ chosen: run phase 'tune' first")

    if "grid" in phases:
        execute([job(a, s, "grid", lam if a.startswith("e29_") else None)
                 for a in GRID_ARMS for s in SEEDS], gpus, args.workers, status,
                "grid")
    if "b" in phases:
        execute([job(a, s, st, lam if a.startswith("e29_") else None)
                 for a in B_ARMS for st in STREAMS_B for s in SEEDS],
                gpus, args.workers, status, "b")
    if "low" in phases:
        execute([job(a, s, sz, lam if a.startswith("e29_") else None)
                 for a in LOW_ARMS for sz in SIZES for s in range(3)],
                gpus, args.workers, status, "low")
    # Fresh seeds 10-19: never used for tuning, λ choice or any design step, so
    # they are the only seeds a "beats BPE" claim may rest on (prereg §5).
    if "fresh" in phases:
        execute([job(a, s, "grid", lam if a.startswith("e29_") else None)
                 for a in GRID_ARMS for s in FRESH_SEEDS],
                gpus, args.workers, status, "fresh_grid")
        execute([job(a, s, st, lam if a.startswith("e29_") else None)
                 for a in B_ARMS for st in STREAMS_B for s in FRESH_SEEDS],
                gpus, args.workers, status, "fresh_b")
    if "lstm" in phases:
        execute([job(a, s, st, None) for a in RNN_ARMS for st in ("grid", *STREAMS_B)
                 for s in SEEDS], gpus, args.workers, status, "lstm")
    if "ladder" in phases:
        execute([job(a, s, "grid", lam if a.startswith("e29_") else None,
                     ladder=True) for a in LADDER_ARMS for s in SEEDS],
                gpus, args.workers, status, "ladder")
    if "ngram" in phases:
        ngram_jobs = [job(a, s, st, None) for a, s in (("ngram_units", 0),
                                                       ("ngram_words", 0))
                      for st in ("grid", *STREAMS_B)]
        execute(ngram_jobs, gpus, args.workers, status, "ngram")

    done = len(list(RUNS.glob("*.json")))
    print(f"finished phases {phases} in {(time.time() - started) / 3600:.2f} h; "
          f"{done} run files in {RUNS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
