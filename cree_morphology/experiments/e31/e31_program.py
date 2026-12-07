"""E31: driver for the neural block.

    python cree_morphology/experiments/e31/e31_program.py --phase neural --gpus 0,2 --per-gpu 3

The design is the prereg's, not this file's: 7 tuned tokenizer arms x 10 seeds x
3 streams.  The two ablation arms are Block K only and are not run here.  Every
job is one `e31_neural.py` call writing
`results/e31_run/<arm>_s<seed>_<stream>_ep<E>.json`; existing files are skipped,
so the grid is resumable.  The epoch count is read from the frozen
preregistration, never from a default in this file.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
RUNS = RES / "e31_run"
LOGS = ROOT / "logs"
PREREG = ROOT / "docs" / "PREREGISTRATION_E31.md"
PY = sys.executable
sys.path.insert(0, str(ROOT))
STREAMS = ("grid", "recomb", "stemhold")
SEEDS = range(10)
TUNING = RES / "e31_tuning.json"


def budget() -> int:
    for line in PREREG.read_text(encoding="utf-8").splitlines():
        if line.startswith("**Frozen budget:**"):
            for tok in line.replace("*", " ").split():
                if tok.isdigit():
                    return int(tok)
    raise SystemExit("the preregistration's Frozen budget line has no number: "
                     "run the ladder and --write before any primary run")


def jobs() -> list[dict]:
    ep = budget()
    out = []
    for stream in STREAMS:
        for seed in SEEDS:
            for arm in __import__("e31_lib").ARMS:
                out.append({"arm": arm, "seed": seed, "stream": stream,
                            "epochs": ep})
    return out


def tag(j: dict) -> str:
    return f"{j['arm']}_s{j['seed']}_{j['stream']}_ep{j['epochs']}"


def path_of(j: dict) -> Path:
    return RUNS / f"{tag(j)}.json"


def finished(j: dict) -> bool:
    """A run is done only if its JSON parses and carries its own identity.

    A worker killed mid-write could leave a truncated file; treating that as
    done would silently drop a run from the grid, so anything unreadable or
    mislabelled is queued again (the worker replaces the file atomically).
    """
    try:
        rec = json.loads(path_of(j).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (rec.get("arm") == j["arm"]
            and rec.get("seed") == j["seed"]
            and rec.get("stream") == j["stream"]
            and rec.get("epochs") == j["epochs"]
            and isinstance(rec.get("c1_doc_bpc"), (int, float)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="neural", choices=("neural", "tune"))
    ap.add_argument("--gpus", default="0,2")
    ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--status", default=str(RES / "e31_program_status.json"))
    args = ap.parse_args()

    if args.phase == "tune":
        return tune_phase(args)
    if not TUNING.exists():
        raise SystemExit("results/e31_tuning.json is missing: tuning must be "
                         "frozen before any neural run")
    RUNS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    gpus = [g for g in args.gpus.split(",") if g.strip()]
    all_jobs = jobs()
    done = [j for j in all_jobs if finished(j)]
    todo = [j for j in all_jobs if not finished(j)]
    partial = [j for j in all_jobs if path_of(j).exists() and not finished(j)]
    print(f"[{args.phase}] {len(all_jobs)} jobs, {len(todo)} to run, "
          f"{len(done)} done, {len(partial)} partial/unreadable to re-run, "
          f"budget {budget()} epochs, {len(gpus) * args.per_gpu} slots", flush=True)
    for j in partial:
        print(f"  re-running {path_of(j).name} (incomplete)", flush=True)

    q: "queue.Queue" = queue.Queue()
    for j in todo:
        q.put(j)
    lock = threading.Lock()
    status = Path(args.status)
    done = [0]

    def loop(gpu: str):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            log = LOGS / f"e31_{tag(j)}.log"
            cmd = [PY, "-W", "ignore", "-u", str(ROOT / "cree_morphology" / "experiments" / "e31" / "e31_neural.py"),
                   "--arm", j["arm"], "--seed", str(j["seed"]),
                   "--stream", j["stream"], "--epochs", str(j["epochs"])]
            t0 = time.time()
            with log.open("w", encoding="utf-8") as fh:
                rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                     env={**os.environ,
                                          "CUDA_VISIBLE_DEVICES": gpu})
            with lock:
                done[0] += 1
                rec = {**j, "status": "ok" if rc == 0 else f"exit {rc}",
                       "seconds": round(time.time() - t0, 1), "gpu": gpu}
                status.write_text(json.dumps(
                    {"done": done[0], "total": len(todo), "last": rec,
                     "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                    indent=1) + "\n", encoding="utf-8")
                print(f"  {rec['status']}: {j['arm']} s{j['seed']} {j['stream']} "
                      f"{rec['seconds']}s [{done[0]}/{len(todo)}]", flush=True)

    threads = [threading.Thread(target=loop, args=(g,))
               for g in gpus for _ in range(max(1, args.per_gpu))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"[{args.phase}] finished {done[0]}/{len(todo)}", flush=True)
    return 0


def tune_phase(args) -> int:
    """Fan out the 12-point search: 7 arms x 12 configs, seed 0, two epochs."""
    PARTS = RES / "e31_tuning_parts"
    PARTS.mkdir(parents=True, exist_ok=True)
    gpus = [g for g in args.gpus.split(",") if g.strip()]
    arms = __import__("e31_lib").ARMS
    todo = [(a, i) for a in arms for i in range(12)
            if not (PARTS / f"{a}_{i}.json").exists()]
    print(f"[tune] {len(todo)} configs to run on {len(gpus) * args.per_gpu} slots",
          flush=True)
    q: "queue.Queue" = queue.Queue()
    for item in todo:
        q.put(item)
    lock = threading.Lock()

    def loop(gpu: str):
        while True:
            try:
                arm, idx = q.get_nowait()
            except queue.Empty:
                return
            log = LOGS / f"e31_tune_{arm}_{idx}.log"
            cmd = [PY, "-W", "ignore", "-u", str(ROOT / "cree_morphology" / "experiments" / "e31" / "e31_neural.py"),
                   "--tune-one", "--arm", arm, "--cfg", str(idx)]
            with log.open("w", encoding="utf-8") as fh:
                rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                     env={**os.environ,
                                          "CUDA_VISIBLE_DEVICES": gpu})
            with lock:
                print(f"  {'ok' if rc == 0 else f'exit {rc}'} {arm} cfg{idx}",
                      flush=True)

    threads = [threading.Thread(target=loop, args=(g,))
               for g in gpus for _ in range(max(1, args.per_gpu))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
