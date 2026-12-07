"""E32: fan out tuning and the exploration grid.  Resumable; skips finished jobs.

    python cree_morphology/experiments/e32/e32_program.py --phase tune  --gpus 0,1,2,3 --per-gpu 4
    python cree_morphology/experiments/e32/e32_program.py --phase grid  --gpus 0,1,2,3 --per-gpu 4
    python cree_morphology/experiments/e32/e32_program.py --phase sweep --gpus 0,1,2,3 --per-gpu 4

`grid` runs seeds 0-9 on the `grid` stream only (the prereg's C1′).  Seeds 10-19
are **never** queued here: confirmation is a separate, explicit step after the
exploration summary has been shown.  Fixed-config arms are not tuned, and
`morf_marg_is` shares `morf_samp_bestpath`'s configuration by registration.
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
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e32.e32_lib as E  # noqa: E402

RES = ROOT / "results"
RUNS = RES / "e32_run"
PARTS = RES / "e32_tuning_parts"
LOGS = ROOT / "logs"
PY = sys.executable
SEEDS = range(10)


def budget() -> int:
    for line in (ROOT / "docs" / "PREREGISTRATION_E32.md").read_text().splitlines():
        if line.startswith("**Frozen budget:**"):
            for tok in line.replace("*", " ").split():
                if tok.isdigit():
                    return int(tok)
    raise SystemExit("no numeric Frozen budget line")


def tag(arm, seed, stream="grid", ep=None) -> str:
    return f"{arm}_s{seed}_{stream}_ep{ep or budget()}"


def done(path: Path, arm, seed, ep) -> bool:
    try:
        r = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (r.get("arm") == arm and r.get("seed") == seed
            and isinstance(r.get("c1_doc_bpc"), (int, float))
            and r.get("epochs") == ep)


def run_jobs(jobs, gpus, per_gpu, label) -> int:
    q: "queue.Queue" = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    n = [0]

    def loop(gpu):
        while True:
            try:
                cmd, logname = q.get_nowait()
            except queue.Empty:
                return
            with (LOGS / logname).open("w") as fh:
                rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                     env={**os.environ,
                                          "CUDA_VISIBLE_DEVICES": gpu})
            with lock:
                n[0] += 1
                print(f"  {'ok' if rc == 0 else f'exit {rc}'} {logname} "
                      f"[{n[0]}/{len(jobs)}]", flush=True)

    th = [threading.Thread(target=loop, args=(g,))
          for g in gpus for _ in range(max(1, per_gpu))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    print(f"[{label}] {n[0]}/{len(jobs)} finished", flush=True)
    return n[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("tune", "grid", "sweep"))
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--per-gpu", type=int, default=4)
    args = ap.parse_args()
    gpus = [g for g in args.gpus.split(",") if g.strip()]
    LOGS.mkdir(exist_ok=True)
    ep = budget()

    if args.phase == "tune":
        jobs = []
        for arm, spec in E.ARMS.items():
            if spec.get("fixed") or arm == "morf_marg_is":
                continue
            for i in range(12):
                if (PARTS / f"{arm}_{i}.json").exists():
                    continue
                jobs.append(([PY, "-u", str(ROOT / "cree_morphology" / "experiments" / "e32" / "e32_neural.py"),
                              "--tune-one", "--arm", arm, "--cfg", str(i)],
                             f"e32_tune_{arm}_{i}.log"))
        print(f"[tune] {len(jobs)} configurations", flush=True)
        run_jobs(jobs, gpus, args.per_gpu, "tune")
        return 0

    if args.phase == "grid":
        jobs = []
        for arm in E.ARMS:
            if arm == "bpe_morphpos_shuf":      # 1-seed control, below
                continue
            for s in SEEDS:
                p = RUNS / f"{tag(arm, s)}.json"
                if done(p, arm, s, ep):
                    continue
                jobs.append(([PY, "-u", str(ROOT / "cree_morphology" / "experiments" / "e32" / "e32_neural.py"),
                              "--arm", arm, "--seed", str(s)], f"{tag(arm, s)}.log"))
        print(f"[grid] {len(jobs)} runs", flush=True)
        run_jobs(jobs, gpus, args.per_gpu, "grid")
        return 0

    # Sweep: the six extra (arm, size) pairs are separate tokenizers and land in a
    # later phase. Keeping it separate stops the driver claiming a phase it cannot run.
    print("[sweep] not started: requires the E32 tokenizer builder", flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
