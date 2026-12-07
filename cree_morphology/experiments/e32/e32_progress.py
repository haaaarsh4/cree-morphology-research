"""E32: read-only progress readout for tuning and the exploration grid.

    python cree_morphology/experiments/e32/e32_progress.py                    # one snapshot
    python cree_morphology/experiments/e32/e32_progress.py --count            # finished grid runs
    python cree_morphology/experiments/e32/e32_progress.py --complete          # exit 0 when everything is done
    python cree_morphology/experiments/e32/e32_progress.py --tuning-complete   # exit 0 when tuning is frozen
    python cree_morphology/experiments/e32/e32_progress.py --stale-minutes 45

Read-only: it opens `results/e32_tuning_parts/*`, `results/e32_run/*`,
the frozen preregistration, `/proc` and `nvidia-smi`, and never starts, stops,
repairs or writes anything.

A tuning configuration counts as finished only when its JSON parses and carries
the identity the driver queued (`arm`, `idx`, numeric `dev_bpc`); a grid run
counts only under the driver's own rule (`e32_program.done`) - arm, seed, a
numeric `c1_doc_bpc` and the frozen epoch count.  A file truncated by a crash is
therefore reported as partial and never counted, exactly as the driver treats it.
Anything that cannot be measured prints PENDING instead of a guessed number.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

try:
    import cree_morphology.experiments.e32.e32_lib as E          # ARMS table only; no tokeniser is built
    import cree_morphology.experiments.e32.e32_program as P      # tag(), SEEDS, RUNS, PARTS, budget(), done()
except Exception as exc:          # a broken module is not "zero progress"
    print(f"cannot import the E32 driver modules: {exc}", file=sys.stderr)
    raise SystemExit(3)

PENDING = "PENDING"
N_CFG = 12                                     # §E's frozen 12-point search
TUNE_ARMS = [a for a, s in E.ARMS.items()
             if not s.get("fixed") and a != "morf_marg_is"]
GRID_ARMS = [a for a in E.ARMS if a != "bpe_morphpos_shuf"]
SEEDS = list(P.SEEDS)


def budget() -> int | None:
    try:
        return P.budget()
    except SystemExit:
        return None


EP = budget()
if EP is None:
    print("no numeric Frozen budget line in docs/PREREGISTRATION_E32.md",
          file=sys.stderr)
    raise SystemExit(3)


# Process and GPU inspection (read-only)

def _cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [a for a in raw.decode("utf-8", "replace").split("\0") if a]


def _elapsed(pid: int) -> float | None:
    """Seconds since the process started, or None when /proc cannot say."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        up = float(Path("/proc/uptime").read_text().split()[0])
        rest = stat.rsplit(")", 1)[-1].split()
        return up - float(rest[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def _procs() -> list[dict]:
    me, out = os.getuid(), []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            if entry.stat().st_uid != me:
                continue
        except OSError:
            continue
        cmd = _cmdline(pid)
        if cmd:
            out.append({"pid": pid, "cmd": cmd})
    return out


def _arg(cmd: list[str], name: str) -> str | None:
    if name in cmd:
        i = cmd.index(name)
        if i + 1 < len(cmd):
            return cmd[i + 1]
    return None


def _smi(args: list[str]) -> str | None:
    try:
        r = subprocess.run(["nvidia-smi", *args], capture_output=True,
                           text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def gpu_mem() -> dict[str, dict] | None:
    out = _smi(["--query-gpu=index,uuid,memory.free,memory.total",
                "--format=csv,noheader,nounits"])
    if out is None:
        return None
    gpus = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus[parts[0]] = {"uuid": parts[1], "free": int(float(parts[2])),
                              "total": int(float(parts[3]))}
        except ValueError:
            continue
    return gpus or None


def pid_gpu() -> dict[int, tuple[str, str]]:
    """pid -> (gpu uuid, used MiB) for every compute process nvidia-smi reports."""
    out = _smi(["--query-compute-apps=pid,gpu_uuid,used_memory",
                "--format=csv,noheader,nounits"])
    found = {}
    for line in (out or "").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            found[int(parts[0])] = (parts[1], parts[2])
        except ValueError:
            continue
    return found


# Run bookkeeping (read-only)

def scan() -> dict:
    """Every count is derived from the driver's own tags and validity rule."""
    tune_n, tune_partial = {}, []
    stamps, tune_secs = [], []
    for arm in TUNE_ARMS:
        n = 0
        for i in range(N_CFG):
            path = P.PARTS / f"{arm}_{i}.json"
            if not path.exists():
                continue
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                tune_partial.append(path.name)
                continue
            if (rec.get("arm") == arm and rec.get("idx") == i
                    and isinstance(rec.get("dev_bpc"), (int, float))):
                n += 1
                try:
                    stamps.append(path.stat().st_mtime)
                except OSError:
                    pass
                secs = rec.get("seconds")
                if isinstance(secs, (int, float)):
                    tune_secs.append(float(secs))
            else:
                tune_partial.append(path.name)
        tune_n[arm] = n

    grid_done: set[tuple[str, int]] = set()
    grid_partial, run_secs = [], []
    for arm in GRID_ARMS:
        for seed in SEEDS:
            path = P.RUNS / f"{P.tag(arm, seed, ep=EP)}.json"
            if not path.exists():
                continue
            if EP is None or P.done(path, arm, seed, EP):
                grid_done.add((arm, seed))
                try:
                    stamps.append(path.stat().st_mtime)
                except OSError:
                    pass
                try:
                    rec = json.loads(path.read_text(encoding="utf-8"))
                    secs = (rec.get("train") or {}).get("seconds")
                    if isinstance(secs, (int, float)):
                        run_secs.append(float(secs))
                except (OSError, ValueError):
                    pass
            else:
                grid_partial.append(path.name)

    expected = {P.tag(a, s, ep=EP) for a in GRID_ARMS for s in SEEDS}
    known = {f"{t}.json" for t in expected}
    stray = sorted(p.name for p in P.RUNS.glob("*.json") if p.name not in known)

    # The tuning table is the driver's marker that configuration is frozen.
    frozen, table_n, table_missing = False, None, None
    try:
        table = json.loads((P.RES / "e32_tuning.json").read_text(encoding="utf-8"))
        table_n = len(table.get("configs") or {})
        table_missing = table.get("missing")
        frozen = not table_missing and all(a in (table.get("configs") or {})
                                           for a in TUNE_ARMS)
    except (OSError, ValueError):
        pass

    tune_valid = sum(tune_n.values())
    tune_total = len(TUNE_ARMS) * N_CFG
    return {"tune_n": tune_n, "tune_partial": tune_partial,
            "tune_valid": tune_valid, "tune_total": tune_total,
            "grid_done": grid_done, "grid_partial": grid_partial,
            "grid_total": len(GRID_ARMS) * len(SEEDS),
            "tune_secs": tune_secs, "run_secs": run_secs,
            "stamps": stamps, "stray": stray,
            "frozen": frozen, "table_n": table_n,
            "table_missing": table_missing}


def tuning_complete(s: dict) -> bool:
    return s["tune_valid"] == s["tune_total"] and s["frozen"]


def grid_complete(s: dict) -> bool:
    return len(s["grid_done"]) == s["grid_total"]


# Rendering

def _bar(n: int, total: int, width: int = 12) -> str:
    filled = int(round(width * n / total)) if total else 0
    return "#" * filled + "." * (width - filled)


def _hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:d}h{(sec % 3600) // 60:02d}m"


def _pct(n: int, total: int) -> str:
    return f"{100.0 * n / total:.1f}%" if total else PENDING


def show(s: dict, stale_minutes: float) -> int:
    n_tune, tune_total = s["tune_valid"], s["tune_total"]
    per_arm = s["tune_n"]
    n_grid, grid_total = len(s["grid_done"]), s["grid_total"]
    now = time.time()

    print("E32 exploration — progress (read-only: this script starts and changes nothing)")
    print(f"  local time {time.strftime('%Y-%m-%d %H:%M:%S')}   "
          f"budget {EP if EP is not None else PENDING} epochs "
          f"(docs/PREREGISTRATION_E32.md)")
    print(f"  totals from the driver's own table: {len(TUNE_ARMS)} tuned arms x "
          f"{N_CFG} configs = {tune_total}; {len(GRID_ARMS)} arms x "
          f"{len(SEEDS)} seeds = {grid_total}")
    print()
    print(f"  TUNING  {n_tune} / {tune_total}  ({_pct(n_tune, tune_total)})   "
          f"{_bar(n_tune, tune_total)}   "
          f"{'table frozen' if s['frozen'] else 'table not frozen'}")
    print(f"  GRID    {n_grid} / {grid_total}  ({_pct(n_grid, grid_total)})   "
          f"{_bar(n_grid, grid_total)}   {grid_total - n_grid} to go")
    if s["tune_partial"]:
        print(f"  PARTIAL tuning {len(s['tune_partial'])} file(s) exist but are "
              f"unreadable or unfinished — not counted, the driver re-runs them: "
              f"{', '.join(s['tune_partial'][:5])}")
    if s["grid_partial"]:
        print(f"  PARTIAL grid   {len(s['grid_partial'])} file(s) exist but are "
              f"unreadable or unfinished — not counted, the driver re-runs them: "
              f"{', '.join(s['grid_partial'][:5])}")
    if s["stray"]:
        print(f"  UNKNOWN {len(s['stray'])} grid JSON file(s) with a tag that is "
              f"not part of the {grid_total}: {', '.join(s['stray'][:5])}")
    if s["table_missing"]:
        print(f"  MERGE   results/e32_tuning.json exists but lists missing "
              f"configurations: {s['table_missing']}")
    print()

    print(f"  per arm — tuning configs / grid seeds (of {N_CFG} and {len(SEEDS)})")
    for arm in E.ARMS:
        if arm in per_arm:
            t = f"{per_arm[arm]:>2}/{N_CFG}"
        elif E.ARMS[arm].get("fixed"):
            t = "fixed"
        else:                                  # morf_marg_is
            t = "shared"
        g = ("    —" if arm == "bpe_morphpos_shuf" else
             f"{sum(1 for a, _ in s['grid_done'] if a == arm):>2}/{len(SEEDS)}")
        note = ""
        if E.ARMS[arm].get("fixed"):
            note = "  (untuned: fixed §E configuration)"
        elif arm == "morf_marg_is":
            note = "  (shares morf_samp_bestpath's configuration)"
        elif arm == "bpe_morphpos_shuf":
            note = "  (1-seed shuffle control, not part of the grid)"
        print(f"    {arm:<18} {t:>7}   {g:>6}{note}")
    print()

    per = [(sd, sum(1 for a, x in s["grid_done"] if x == sd)) for sd in SEEDS]
    print(f"  per seed block ({len(GRID_ARMS)} grid arms each)")
    for start in range(0, len(per), 5):
        chunk = "   ".join(f"s{sd} {n:>2}/{len(GRID_ARMS)}" for sd, n in per[start:start + 5])
        print(f"    {chunk}")
    print()

    # Liveness
    procs = _procs()
    pipe = [p for p in procs
            if any(c.endswith("scripts/e32_explore.sh") for c in p["cmd"])]
    prog = [p for p in procs
            if any(c.endswith("cree_morphology/experiments/e32/e32_program.py") for c in p["cmd"])]
    tune_workers = [p for p in procs
                    if any(c.endswith("cree_morphology/experiments/e32/e32_neural.py") for c in p["cmd"])
                    and "--tune-one" in p["cmd"]]
    grid_workers = [p for p in procs
                    if any(c.endswith("cree_morphology/experiments/e32/e32_neural.py") for c in p["cmd"])
                    and "--arm" in p["cmd"] and "--tune-one" not in p["cmd"]
                    and "--tune-merge" not in p["cmd"]]
    merged = [p for p in procs
              if any(c.endswith("cree_morphology/experiments/e32/e32_neural.py") for c in p["cmd"])
              and "--tune-merge" in p["cmd"]]
    wrapped = any(os.path.basename(p["cmd"][0]) == "flock" for p in prog)

    print("  DRIVER")
    if prog or pipe:
        for p in prog:
            el = _elapsed(p["pid"])
            phase = _arg(p["cmd"], "--phase") or PENDING
            print(f"    ALIVE pid {p['pid']}, up "
                  f"{_hms(el) if el is not None else PENDING}, phase {phase}"
                  + ("  [under flock: single-copy lock held]" if wrapped else ""))
        for p in pipe:
            el = _elapsed(p["pid"])
            print(f"    ALIVE wrapper pid {p['pid']} (scripts/e32_explore.sh), up "
                  f"{_hms(el) if el is not None else PENDING}")
    else:
        print("    NOT RUNNING — the exploration is stopped or between phases")
    if merged:
        print("    merging the tuning table right now "
              f"(pid {merged[0]['pid']})")
    print(f"  WORKERS tuning {len(tune_workers)}   grid {len(grid_workers)} running now")

    gpumap, pidmap = gpu_mem(), pid_gpu()
    uuid2idx = {v["uuid"]: k for k, v in (gpumap or {}).items()}
    live = tune_workers + grid_workers
    if live:
        by_gpu: dict[str, list[str]] = {}
        for p in live:
            if "--tune-one" in p["cmd"]:
                label = (f"tune {_arg(p['cmd'], '--arm') or PENDING}-"
                         f"{_arg(p['cmd'], '--cfg') or '?'}")
            else:
                label = (f"{_arg(p['cmd'], '--arm') or PENDING} "
                         f"s{_arg(p['cmd'], '--seed') or '?'} "
                         f"{_arg(p['cmd'], '--stream') or 'grid'}")
            info = pidmap.get(p["pid"])
            if info is None:
                idx, mem = PENDING, ""
            else:
                uuid, used = info
                idx = uuid2idx.get(uuid, PENDING)
                mem = f" ({used} MiB)"
            by_gpu.setdefault(idx, []).append(label + mem)
        for idx in sorted(by_gpu, key=lambda x: (x == PENDING, x)):
            g = (gpumap or {}).get(idx)
            where = (f"GPU {idx}: free {g['free'] / 1024:.1f} / "
                     f"{g['total'] / 1024:.1f} GiB") if g else f"GPU {idx}"
            print(f"    {where} -> {', '.join(by_gpu[idx])}")
    if gpumap is None:
        print(f"    GPU table {PENDING} (nvidia-smi unavailable)")
    print()

    # Timing
    print("  TIMING")
    if s["run_secs"]:
        mean = statistics.mean(s["run_secs"])
        print(f"    mean {mean:.0f} s per finished grid run (train.seconds, "
              f"n={len(s['run_secs'])}; min {min(s['run_secs']):.0f}, "
              f"max {max(s['run_secs']):.0f})")
        remaining = grid_total - n_grid
        if not remaining:
            print("    ETA none — grid complete")
        elif grid_workers:
            eta = mean * remaining / len(grid_workers)
            print(f"    ETA ~{eta / 3600:.1f} h — ESTIMATE: {remaining} remaining x "
                  f"{mean:.0f} s / {len(grid_workers)} live grid worker(s); training "
                  f"time only, evaluation and GPU contention not included")
        else:
            print("    ETA PENDING — no live grid worker, so the rate is unknown")
    else:
        print("    mean per-grid-run time PENDING (no finished grid run yet)")
        print("    ETA PENDING (no finished grid run yet)")

    if s["tune_secs"] and n_tune < tune_total:
        tmean = statistics.mean(s["tune_secs"])
        remaining = tune_total - n_tune
        if tune_workers:
            eta = tmean * remaining / len(tune_workers)
            print(f"    tuning: mean {tmean:.0f} s per configuration "
                  f"(n={len(s['tune_secs'])}); ETA ~{eta / 3600:.1f} h — ESTIMATE: "
                  f"{remaining} x {tmean:.0f} s / {len(tune_workers)} live tuning "
                  f"worker(s), contention not included")
        else:
            print(f"    tuning: mean {tmean:.0f} s per configuration; ETA PENDING "
                  f"(no live tuning worker)")
    elif n_tune == tune_total and not s["frozen"]:
        print("    tuning: all configurations present, waiting for the merge")
    print()

    print("  LAST FINISH")
    if s["stamps"]:
        last = max(s["stamps"])
        age_min = (now - last) / 60.0
        print(f"    {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(last))} "
              f"({age_min:.0f} min ago; tuning configs and grid runs together)")
        if age_min > stale_minutes:
            print(f"    WARNING nothing has finished in {age_min:.0f} minutes "
                  f"(threshold {stale_minutes:.0f}): the exploration may be stalled. "
                  f"Check the DRIVER line above and logs/e32_explore.log")
    else:
        print("    PENDING (nothing finished yet)")
    print()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="E32 exploration progress (read-only)")
    ap.add_argument("--count", action="store_true",
                    help="print only the number of finished grid runs")
    ap.add_argument("--complete", action="store_true",
                    help="exit 0 only when tuning is frozen and all grid runs exist")
    ap.add_argument("--tuning-complete", action="store_true",
                    help="exit 0 only when all tuning configurations and the table exist")
    ap.add_argument("--stale-minutes", type=float, default=45.0,
                    help="warn when nothing finished for this long (default 45)")
    args = ap.parse_args()

    s = scan()
    if args.count:
        print(len(s["grid_done"]))
        return 0
    if args.tuning_complete:
        return 0 if tuning_complete(s) else 1
    if args.complete:
        return 0 if (tuning_complete(s) and grid_complete(s)) else 1
    return show(s, args.stale_minutes)


if __name__ == "__main__":
    raise SystemExit(main())
