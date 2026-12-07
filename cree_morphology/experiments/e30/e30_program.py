"""E30: run the exploration grid (seeds 0-9) for the frozen preregistration.

    python cree_morphology/experiments/e30/e30_program.py --gpus 0,2 --phase explore

Design frozen in ``docs/PREREGISTRATION_E30.md``:

* primary systems (bpe, e29_r5, samds, samds_no_prop, samds_no_reuse) on all
  three streams, seeds 0-9;
* secondary systems (unigram, morfessor) on ``grid`` only, seeds 0-9 (they enter
  the boundary-agreement and C1 tables, not a primary comparison);
* confirmation seeds 10-19 are **not** launched here; ``--phase confirm`` exists
  but refuses unless ``--unlock`` is passed after the exploration summary.

Every job is one ``cree_morphology/experiments/e30/e30_run.py`` call writing
``results/e30_run/<arm>_s<seed>_<stream>_ep<E>.json``; existing files are
skipped, so the programme is resumable.  One job per GPU at a time.
"""
from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
RUNS = RES / "e30_run"
LOGS = ROOT / "logs"
PY = sys.executable
PREREG = ROOT / "docs" / "PREREGISTRATION_E30.md"

PRIMARY = ("bpe", "e29_r5", "samds", "samds_no_prop", "samds_no_reuse")
SECONDARY = ("unigram", "morfessor")
STREAMS = ("grid", "recomb", "stemhold")
EXPLORE = range(10)
CONFIRM = range(10, 20)
# Measured E29 cost per step (train only); used only to order the queue.
SEC_PER_STEP = {"bpe": 0.020, "unigram": 0.022, "morfessor": 0.025,
                "samds": 0.021, "samds_no_prop": 0.021,
                "samds_no_reuse": 0.021, "e29_r5": 0.139}


def epochs() -> int:
    """The frozen budget, read from the preregistration (single source of truth)."""
    text = PREREG.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("**Frozen budget:**"):
            for tok in line.replace("*", " ").split():
                if tok.isdigit():
                    return int(tok)
    raise SystemExit("preregistration has no '**Frozen budget:**' line")


def tag(j: dict) -> str:
    return f"{j['arm']}_s{j['seed']}_{j['stream']}_ep{j['epochs']}"


def path_of(j: dict) -> Path:
    return RUNS / f"{tag(j)}.json"


def jobs_for(seeds) -> list[dict]:
    """Stream-major queue: the primary B1 block first, then stems, then grid.

    The set of jobs is exactly the frozen design; only the order differs.  If
    the grid is interrupted, the block that carries the central claim (held-out
    combinations) is already complete rather than a seed-interleaved sliver.
    """
    ep = epochs()
    out = []
    for st in ("recomb", "stemhold", "grid"):
        for s in seeds:
            for a in PRIMARY:
                out.append({"arm": a, "seed": s, "stream": st, "epochs": ep})
    for s in seeds:
        for a in SECONDARY:
            out.append({"arm": a, "seed": s, "stream": "grid", "epochs": ep})
    return out


def plan(jobs: list[dict], gpus: list[int]) -> list[dict]:
    """Cost-balanced, block-preserving assignment.

    Blocks are stream groups in queue order; inside a block the longest jobs go
    first (LPT) and are dealt round-robin, so each GPU receives a similar total
    cost and no GPU sits idle behind a single long job.
    """
    for j in jobs:
        j["cost_s"] = round(j["epochs"] * (64_361 // 16) * SEC_PER_STEP[j["arm"]], 1)
    blocks: list[list[dict]] = []
    for j in jobs:
        if not blocks or blocks[-1][0]["stream"] != j["stream"]:
            blocks.append([])
        blocks[-1].append(j)
    for block in blocks:
        for i, j in enumerate(sorted(block, key=lambda x: -x["cost_s"])):
            j["gpu"] = gpus[i % len(gpus)]
    return jobs


def run_job(j: dict) -> dict:
    log = LOGS / f"e30_{tag(j)}.log"
    cmd = [PY, "-W", "ignore", "-u", str(ROOT / "cree_morphology" / "experiments" / "e30" / "e30_run.py"),
           "--arm", j["arm"], "--seed", str(j["seed"]),
           "--stream", j["stream"], "--epochs", str(j["epochs"]),
           "--device", f"cuda:{j['gpu']}", "--out", str(RUNS)]
    t0 = time.time()
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    return {**j, "status": "ok" if rc == 0 else f"exit {rc}",
            "seconds": round(time.time() - t0, 1), "log": str(log)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,2")
    ap.add_argument("--per-gpu", type=int, default=1,
                    help="concurrent jobs per GPU (small models; watch memory)")
    ap.add_argument("--phase", default="explore",
                    choices=("explore", "confirm"))
    ap.add_argument("--unlock", action="store_true",
                    help="allow confirmation seeds (only after the exploration summary)")
    ap.add_argument("--status", default=str(RES / "e30_program_status.json"))
    args = ap.parse_args()
    gpus = [int(g) for g in args.gpus.split(",") if g.strip() != ""]
    RUNS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.phase == "confirm" and not args.unlock:
        raise SystemExit("confirmation seeds are locked until the prereg is frozen "
                         "and the exploration summary has been shown")
    seeds = EXPLORE if args.phase == "explore" else CONFIRM
    jobs = plan(jobs_for(seeds), gpus)
    todo = [j for j in jobs if not path_of(j).exists()]
    print(f"[{args.phase}] {len(jobs)} jobs, {len(todo)} to run, "
          f"{len(jobs) - len(todo)} done, budget {epochs()} epochs, "
          f"{max(1, len(gpus) * max(1, args.per_gpu))} slots", flush=True)
    status = Path(args.status)
    done: list[dict] = []
    lock = threading.Lock()
    per_gpu: dict[int, "queue.Queue[dict]"] = {g: queue.Queue() for g in gpus}
    for j in todo:
        per_gpu[j["gpu"]].put(j)

    def loop(gpu: int) -> None:
        pending = per_gpu[gpu]
        while True:
            try:
                j = pending.get_nowait()
            except queue.Empty:
                return
            rec = run_job(j)
            with lock:
                done.append(rec)
                status.write_text(json.dumps(
                    {"phase": args.phase, "done": len(done), "total": len(todo),
                     "last": rec,
                     "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                    indent=1) + "\n", encoding="utf-8")
                print(f"  [{args.phase}] {rec['status']}: {rec['arm']} "
                      f"s{rec['seed']} {rec['stream']} {rec['seconds']}s",
                      flush=True)

    slots = max(1, len(gpus) * max(1, args.per_gpu))
    threads = [threading.Thread(target=loop, args=(g,))
               for g in gpus for _ in range(max(1, args.per_gpu))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = sum(1 for d in done if d["status"] == "ok")
    print(f"[{args.phase}] finished {ok}/{len(todo)} ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
