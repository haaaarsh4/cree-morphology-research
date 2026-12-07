"""E31: the dev-only epoch ladder (§G) and its mechanical decision rule.

    python cree_morphology/experiments/e31/e31_budget.py --gpus 0,2        # 2 arms x 4 counts x 3 seeds
    python cree_morphology/experiments/e31/e31_budget.py --decide --write  # apply the rule, print the result

Exploratory, dev-only, no test set, no Holm family.  It exists to choose the
epoch count by a rule instead of by taste: the smallest E in {1,2,4,8} whose dev
bits/char changes by less than 0.01 between E and the next doubling for **both**
arms; otherwise 8.  `--write` rewrites the `**Frozen budget:**` line in
`docs/PREREGISTRATION_E31.md` - nothing else in that file is touched.

The ladder uses the E29/E30 default model shape (d = 188, no dropout, wd 0.01):
the budget is a property of the corpus and the epochs, not of the tuned
configuration, and tuning happens after the budget is frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import queue
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402
import cree_morphology.experiments.e31.e31_neural as N  # noqa: E402

RES = ROOT / "results"
OUT = RES / "e31_budget"
PREREG = ROOT / "docs" / "PREREGISTRATION_E31.md"
EPOCHS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
ARMS = ("bpe", "samds")
TOL = 0.01


def one(arm: str, seed: int, epochs: int) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"dropout": 0.0, "width": 188, "weight_decay": 0.01}
    tok = L.Tok(arm)
    st = L.streams()
    wins = L.windows_for(tok, st["grid"])
    dev = L.windows_for(tok, st["dev"])
    model = N.build(arm, cfg, seed)
    model.wd = cfg["weight_decay"]
    t0 = time.time()
    info = N.train(model, tok, wins, epochs, device, patience=10 ** 6, log=False)
    dev_bpc = N.score(model, tok, dev, device)
    return {"arm": arm, "seed": seed, "epochs": epochs,
            "dev_bpc": round(dev_bpc, 4), "seconds": round(time.time() - t0, 1),
            "windows": len(wins), "config": cfg, "train": info}


def decide() -> dict:
    rows = []
    for p in sorted(OUT.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append(d)
    means = {}
    for r in rows:
        means.setdefault((r["arm"], r["epochs"]), []).append(r["dev_bpc"])
    table = [{"arm": a, "epochs": e, "seeds": len(v),
              "dev_bpc": round(statistics.mean(v), 4),
              "sd": round(statistics.stdev(v), 4) if len(v) > 1 else None}
             for (a, e), v in sorted(means.items())]
    have = {(t["arm"], t["epochs"]) for t in table}
    complete = all((a, e) in have for a in ARMS for e in EPOCHS)
    chosen, why = 8, "no doubling met the tolerance for both arms"
    if complete:
        by = {(t["arm"], t["epochs"]): t["dev_bpc"] for t in table}
        for i, e in enumerate(EPOCHS[:-1]):
            nxt = EPOCHS[i + 1]
            if all(abs(by[(a, e)] - by[(a, nxt)]) < TOL for a in ARMS):
                chosen, why = e, (f"smallest E whose change to 2E is < {TOL} "
                                  f"for both arms")
                break
    gaps = {}
    if complete:
        by = {(t["arm"], t["epochs"]): t["dev_bpc"] for t in table}
        for e in EPOCHS:
            gaps[str(e)] = round(by[("samds", e)] - by[("bpe", e)], 4)
    return {"rows": len(rows), "table": table, "complete": complete,
            "chosen": chosen, "reason": why, "samds_minus_bpe": gaps}


def write_budget(value: int) -> str:
    text = PREREG.read_text(encoding="utf-8")
    lines = text.splitlines()
    out, done = [], False
    for line in lines:
        if line.startswith("**Frozen budget:**"):
            out.append(f"**Frozen budget:** {value} epochs")
            done = True
        else:
            out.append(line)
    if not done:
        raise SystemExit("preregistration has no '**Frozen budget:**' line")
    updated = "\n".join(out) + "\n"
    PREREG.write_text(updated, encoding="utf-8")
    return hashlib.sha256(updated.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,2")
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.decide:
        d = decide()
        (RES / "e31_budget_decision.json").write_text(
            json.dumps(d, indent=1) + "\n", encoding="utf-8")
        print(f"{d['rows']} runs, complete={d['complete']}")
        for t in d["table"]:
            print(f"  {t['arm']:<6} E={t['epochs']:<2} seeds={t['seeds']} "
                  f"dev={t['dev_bpc']} sd={t['sd']}")
        print(f"chosen: {d['chosen']} ({d['reason']})")
        print(f"samds-bpe by epoch: {d['samds_minus_bpe']}")
        if args.write and d["complete"]:
            print(f"prereg sha256 after freeze: {write_budget(d['chosen'])}")
        return 0

    todo = []
    for arm in ARMS:
        for seed in SEEDS:
            for e in EPOCHS:
                p = OUT / f"{arm}_s{seed}_ep{e}.json"
                if not p.exists():
                    todo.append((arm, seed, e, p))
    print(f"{len(todo)} ladder runs to do", flush=True)
    if not todo:
        return 0

    gpus = [g for g in args.gpus.split(",") if g.strip()]
    q: "queue.Queue" = queue.Queue()
    for item in sorted(todo, key=lambda x: -x[2]):     # longest first
        q.put(item)
    lock = threading.Lock()

    def loop(gpu: str):
        while True:
            try:
                arm, seed, e, path = q.get_nowait()
            except queue.Empty:
                return
            env = {"CUDA_VISIBLE_DEVICES": gpu}
            log = ROOT / "logs" / f"e31_budget_{arm}_s{seed}_ep{e}.log"
            with log.open("w", encoding="utf-8") as fh:
                fh.write(f"{arm} seed {seed} epochs {e} gpu {gpu}\n")
            cmd = [sys.executable, "-W", "ignore", "-u",
                   str(ROOT / "cree_morphology" / "experiments" / "e31" / "e31_budget.py"), "--one",
                   "--arm", arm, "--seed", str(seed), "--epochs", str(e),
                   "--out", str(path)]
            rc = subprocess.call(cmd, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.STDOUT,
                                 env={**__import__("os").environ, **env})
            with lock:
                print(f"  {'ok' if rc == 0 else f'exit {rc}'} {arm} s{seed} "
                      f"E{e}", flush=True)

    threads = [threading.Thread(target=loop, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0


def main_one() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", action="store_true")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = one(args.arm, args.seed, args.epochs)
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "train"}))
    return 0


if __name__ == "__main__":
    if "--one" in sys.argv:
        raise SystemExit(main_one())
    raise SystemExit(main())
