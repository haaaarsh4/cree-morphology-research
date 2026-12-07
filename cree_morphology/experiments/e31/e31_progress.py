"""E31: read-only progress readout for the 210-run neural grid.

    python cree_morphology/experiments/e31/e31_progress.py                  # one snapshot
    python cree_morphology/experiments/e31/e31_progress.py --count          # finished runs, one integer
    python cree_morphology/experiments/e31/e31_progress.py --stale-minutes 90

Read-only: it opens `results/e31_run/*.json`, `/proc` and `nvidia-smi`,
and never starts, stops, repairs or writes anything.  A run counts as finished
only when its JSON parses and carries the identity the driver queued - the same
rule the driver uses to decide what to skip - so a file truncated by a crash is
reported as partial and never counted as a result.  Anything that cannot be
measured prints PENDING instead of a guessed number.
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

import cree_morphology.experiments.e31.e31_program as P  # noqa: E402  (import is side-effect free: nothing runs, nothing writes)

PENDING = "PENDING"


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
    jobs = P.jobs()
    done, partial = [], []
    for j in jobs:
        if P.finished(j):
            done.append(j)
        elif P.path_of(j).exists():
            partial.append(j)
    seconds, stamps = [], []
    for j in done:
        path = P.path_of(j)
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            secs = (rec.get("train") or {}).get("seconds")
            if isinstance(secs, (int, float)):
                seconds.append(float(secs))
        except (OSError, ValueError):
            pass
        try:
            stamps.append(path.stat().st_mtime)
        except OSError:
            pass
    known = {P.tag(j) for j in jobs}
    stray = sorted(p.name for p in P.RUNS.glob("*.json") if p.stem not in known)
    return {"jobs": jobs, "done": done, "partial": partial,
            "seconds": seconds, "stamps": stamps, "stray": stray}


def _bar(n: int, total: int, width: int = 12) -> str:
    filled = int(round(width * n / total)) if total else 0
    return "#" * filled + "." * (width - filled)


def _hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:d}h{(sec % 3600) // 60:02d}m"


def main() -> int:
    ap = argparse.ArgumentParser(description="E31 neural grid progress (read-only)")
    ap.add_argument("--count", action="store_true",
                    help="print only the number of finished runs")
    ap.add_argument("--stale-minutes", type=float, default=45.0,
                    help="warn when no run finished for this long (default 45)")
    args = ap.parse_args()

    s = scan()
    jobs, done, partial = s["jobs"], s["done"], s["partial"]
    total = len(jobs)
    epochs = jobs[0]["epochs"] if jobs else None

    if args.count:
        print(len(done))
        return 0

    pct = 100.0 * len(done) / total if total else 0.0
    now = time.time()
    print("E31 neural block — progress (read-only: this script starts and changes nothing)")
    print(f"  local time {time.strftime('%Y-%m-%d %H:%M:%S')}   "
          f"budget {epochs if epochs is not None else PENDING} epochs "
          f"(docs/PREREGISTRATION_E31.md)")
    print()
    print(f"  FINISHED  {len(done)} / {total}  ({pct:.1f}%)   "
          f"{total - len(done)} to go   {_bar(len(done), total)}")
    if partial:
        print(f"  PARTIAL   {len(partial)} file(s) exist but are unreadable or "
              f"unfinished — not counted, the driver re-runs them")
        for j in partial[:5]:
            print(f"            {P.path_of(j).name}")
    if s["stray"]:
        print(f"  UNKNOWN   {len(s['stray'])} JSON file(s) with an unexpected tag "
              f"(not part of the 210): {', '.join(s['stray'][:5])}")
    print()

    streams = list(dict.fromkeys(j["stream"] for j in jobs))
    arms = list(dict.fromkeys(j["arm"] for j in jobs))
    seeds = sorted({j["seed"] for j in jobs})
    done_tags = {P.tag(j) for j in done}

    def count(stream=None, arm=None, seed=None) -> int:
        return sum(1 for j in jobs
                   if (stream is None or j["stream"] == stream)
                   and (arm is None or j["arm"] == arm)
                   and (seed is None or j["seed"] == seed)
                   and P.tag(j) in done_tags)

    print("  per stream")
    for st in streams:
        n, t = count(stream=st), sum(1 for j in jobs if j["stream"] == st)
        print(f"    {st:<10} {n:>3}/{t:<3} {_bar(n, t)}")
    print("  per arm (all three streams)")
    for arm in arms:
        n, t = count(arm=arm), sum(1 for j in jobs if j["arm"] == arm)
        print(f"    {arm:<16} {n:>3}/{t:<3} {_bar(n, t)}")
    print("  per seed block (all seven arms)")
    per = [(seed, count(seed=seed), sum(1 for j in jobs if j["seed"] == seed))
           for seed in seeds]
    for start in range(0, len(per), 5):
        chunk = "   ".join(f"s{sd} {n:>2}/{t}" for sd, n, t in per[start:start + 5])
        print(f"    {chunk}")
    print()

    procs = _procs()
    # The watchdog starts the driver as `flock ... python e31_program.py`, so one
    # driver appears as two processes: report the interpreter only, and say
    # whether the single-copy lock wrapper is there.
    prog = [p for p in procs
            if any(c.endswith("cree_morphology/experiments/e31/e31_program.py") for c in p["cmd"])
            and _arg(p["cmd"], "--phase") == "neural"]
    wrapped = any(os.path.basename(p["cmd"][0]) == "flock" for p in prog)
    drv = [p for p in prog if os.path.basename(p["cmd"][0]) != "flock"] or prog
    workers = [p for p in procs
               if any(c.endswith("cree_morphology/experiments/e31/e31_neural.py") for c in p["cmd"])
               and "--tune" not in p["cmd"] and "--tune-one" not in p["cmd"]]
    gpumap, pidmap = gpu_mem(), pid_gpu()
    uuid2idx = {v["uuid"]: k for k, v in (gpumap or {}).items()}

    print("  DRIVER (cree_morphology/experiments/e31/e31_program.py --phase neural)")
    if drv:
        for p in drv:
            el = _elapsed(p["pid"])
            print(f"    ALIVE pid {p['pid']}, up "
                  f"{_hms(el) if el is not None else PENDING}"
                  + ("  [under flock: single-copy lock held]" if wrapped else ""))
    else:
        print("    NOT RUNNING — the grid is stopped")
    print(f"  WORKERS {len(workers)} running now")
    if workers:
        by_gpu: dict[str, list[str]] = {}
        for p in workers:
            label = (f"{_arg(p['cmd'], '--arm') or PENDING} "
                     f"s{_arg(p['cmd'], '--seed') or '?'} "
                     f"{_arg(p['cmd'], '--stream') or '?'}")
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
        if gpumap:
            free = ", ".join(f"{k}:{v['free'] / 1024:.1f}G" for k, v in
                             sorted(gpumap.items(), key=lambda kv: int(kv[0])))
            print(f"    all GPUs free: {free}")
    else:
        print("    none — no e31_neural.py worker is running")
    if gpumap is None:
        print(f"    GPU table {PENDING} (nvidia-smi unavailable)")
    print()

    remaining = total - len(done)
    print("  TIMING")
    if s["seconds"]:
        mean = statistics.mean(s["seconds"])
        print(f"    mean {mean:.0f} s per finished run (train.seconds, "
              f"n={len(s['seconds'])}; min {min(s['seconds']):.0f}, "
              f"max {max(s['seconds']):.0f})")
        if workers and remaining:
            eta = mean * remaining / len(workers)
            print(f"    ETA ~{eta / 3600:.1f} h — ESTIMATE: {remaining} remaining x "
                  f"{mean:.0f} s / {len(workers)} live worker(s); training time only, "
                  f"evaluation and GPU contention not included")
        elif not remaining:
            print("    ETA none — grid complete")
        else:
            print("    ETA PENDING — no live worker, so the rate is unknown")
    else:
        print("    mean per-run time PENDING (no finished run yet)")
        print("    ETA PENDING (no finished run yet)")
    print()

    print("  LAST FINISH")
    if s["stamps"]:
        last = max(s["stamps"])
        age_min = (now - last) / 60.0
        print(f"    {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(last))} "
              f"({age_min:.0f} min ago)")
        if age_min > args.stale_minutes:
            print(f"    WARNING nothing has finished in {age_min:.0f} minutes "
                  f"(threshold {args.stale_minutes:.0f}): the grid may be stalled. "
                  f"Check the driver line above and logs/e31_neural.log")
    else:
        print("    PENDING (no finished run yet)")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
