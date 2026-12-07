"""E30 budget-confound check: EXPLORATORY, dev carve-out only.

The E29 grid trained for a fixed 4,000 steps, which is ~0.99 epochs of the
64,361-sentence ``grid`` stream.  Every neural arm therefore stopped at roughly
one epoch.  Before freezing the E30 budget this script asks one question:

    Does the E29 C1 gap (e29_r5 worse than BPE on lm_test) shrink when both
    arms are trained for 1, 2 and 4 epochs instead of 4,000 steps?

It is **exploratory**: 2 arms x 3 epoch counts x 3 seeds (0-2), evaluated on the
2,000-sentence dev carve-out only (never lm_test, never the held-out word
streams).  Nothing here enters an E30 endpoint or the Holm family; the numbers
exist solely to justify the budget written into ``docs/PREREGISTRATION_E30.md``.
E29's frozen ``results/e29_run/`` files are never read for writing and never
modified - every output goes to ``results/e30_budget/``.

    python cree_morphology/experiments/e30/e30_budget.py --gpus 0,2                 # driver
    python cree_morphology/experiments/e30/e30_budget.py --worker --arm bpe --seed 0 --epochs 2 --gpu 0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_run as R  # noqa: E402

RES = ROOT / "results"
OUT = RES / "e30_budget"
LOGS = ROOT / "logs"
PY = sys.executable
ARMS = ("bpe", "e29_r5")
EPOCHS = (1, 2, 4)
SEEDS = (0, 1, 2)
# Measured E29 cost per step (train only, 4,000 steps, GPU): used to balance
# the two-GPU queue, never reported as a result.
SEC_PER_STEP = {"bpe": 0.020, "e29_r5": 0.139}
# One job per GPU at a time: the chunk arm's DP tensors are large and GPU 2 is
# shared with another user, so queueing is not optional.
JOBS_PER_GPU = 1


def worker_count(gpus: list[int]) -> int:
    return max(1, len(gpus) * JOBS_PER_GPU)


def steps_for_epochs(n_sentences: int, epochs: int) -> int:
    """One epoch = one pass of whole batches over the stream."""
    return int(epochs) * (int(n_sentences) // R.BATCH)


def frozen_lambda() -> float:
    return float(json.loads((RES / "e29_lambda.json").read_text(encoding="utf-8"))
                 ["selected_lambda"])


def tag(arm: str, seed: int, epochs: int) -> str:
    return f"{arm}_s{seed}_ep{epochs}"


def plan(n_sentences: int, gpus: list[int]) -> list[dict]:
    """18 jobs, assigned greedily to the least-loaded GPU by predicted seconds."""
    load = {g: 0.0 for g in gpus}
    jobs = []
    raw = [(a, s, e) for a in ARMS for e in EPOCHS for s in SEEDS]
    for arm, seed, epochs in raw:
        steps = steps_for_epochs(n_sentences, epochs)
        cost = steps * SEC_PER_STEP[arm]
        gpu = min(load, key=lambda g: (load[g], g))
        load[gpu] += cost
        jobs.append({"arm": arm, "seed": seed, "epochs": epochs,
                     "steps": steps, "gpu": gpu, "cost_s": round(cost, 1)})
    return jobs


def run_one(arm: str, seed: int, epochs: int, gpu: int, outdir: Path) -> dict:
    import torch

    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    sents = R.load_stream("grid")
    steps = steps_for_epochs(len(sents), epochs)
    lam = frozen_lambda()
    torch.manual_seed(seed)          # Seed before construction, as in E29.
    import random
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, tok = R.build(arm, seed)
    params, delta = R.budget(model, arm)
    info = R.train(model, arm, tok, sents, steps, seed, device,
                   lam if arm.startswith("e29_") else 0.03)
    if arm.startswith("e29_"):
        model.mdl = False             # Training objective only; likelihood unchanged.
    dev = R.dev_sentences()
    dev_bpc = (R.bpc_text_bpe(model, tok, dev, device) if tok is not None
               else R.bpc_text_chars(model, dev, device))
    return {"kind": "exploratory_dev_budget_check",
            "note": "dev carve-out only; not an E30 endpoint; not in any Holm family",
            "arm": arm, "seed": seed, "epochs": epochs, "steps": steps,
            "sentences": len(sents), "lam": lam if arm.startswith("e29_") else None,
            "params": params, "delta_params_pct": delta,
            "dev_bpc": round(dev_bpc, 4), "train": info,
            "device": str(device), "torch": torch.__version__}


def worker(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag(args.arm, args.seed, args.epochs)}.json"
    if path.exists() and not args.force:
        print(f"{path.name} exists; use --force", flush=True)
        return 0
    t0 = time.time()
    payload = run_one(args.arm, args.seed, args.epochs, args.gpu, OUT)
    payload["wall_seconds"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"{path.name}: dev {payload['dev_bpc']} "
          f"({payload['wall_seconds']}s)", flush=True)
    return 0


def driver(args) -> int:
    import threading

    gpus = [int(g) for g in args.gpus.split(",") if g.strip() != ""]
    n = len(R.load_stream("grid"))
    jobs = plan(n, gpus)
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs
            if not (OUT / f"{tag(j['arm'], j['seed'], j['epochs'])}.json").exists()]
    print(f"[budget] {len(jobs)} jobs, {len(todo)} to run, "
          f"{len(jobs) - len(todo)} done; {n} sentences/epoch", flush=True)
    status = OUT / "status.json"
    done: list[dict] = []
    lock = threading.Lock()
    import queue
    pending: "queue.Queue[dict]" = queue.Queue()
    for j in todo:
        pending.put(j)

    def one(j: dict) -> None:
        log = LOGS / f"e30_budget_{tag(j['arm'], j['seed'], j['epochs'])}.log"
        cmd = [PY, "-W", "ignore", "-u", str(Path(__file__)), "--worker",
               "--arm", j["arm"], "--seed", str(j["seed"]),
               "--epochs", str(j["epochs"]), "--gpu", str(j["gpu"])]
        t0 = time.time()
        with log.open("w", encoding="utf-8") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
        rec = {**j, "status": "ok" if rc == 0 else f"exit {rc}",
               "seconds": round(time.time() - t0, 1), "log": str(log)}
        with lock:
            done.append(rec)
            status.write_text(json.dumps(
                {"label": "e30_budget", "done": len(done), "total": len(todo),
                 "last": rec,
                 "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                indent=1) + "\n", encoding="utf-8")
            print(f"  [budget] {rec['status']}: {j['arm']} s{j['seed']} "
                  f"ep{j['epochs']} {rec['seconds']}s", flush=True)

    def loop() -> None:
        while True:
            try:
                j = pending.get_nowait()
            except queue.Empty:
                return
            one(j)

    threads = [threading.Thread(target=loop)
               for _ in range(worker_count(gpus))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"[budget] finished: {sum(1 for d in done if d['status'] == 'ok')}/"
          f"{len(todo)} ok", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, choices=EPOCHS)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.worker:
        if args.arm is None or args.epochs is None:
            ap.error("--worker needs --arm and --epochs")
        return worker(args)
    return driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
