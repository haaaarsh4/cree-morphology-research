"""E31: the neural block: one unit LM, no truncation, tuned on dev only.

    python cree_morphology/experiments/e31/e31_neural.py --arm bpe --seed 0 --stream grid
    python cree_morphology/experiments/e31/e31_neural.py --tune --arm bpe
    python cree_morphology/experiments/e31/e31_neural.py --freeze-check

Model: `e29_model.BpeLM` at the shared 1.9 M-parameter budget, reused unchanged
(vocab 1,028, ctx 128, dropout 0.0 by default).  The only difference from
E29/E30 is the *input*: `e31_lib.windows` cuts each unit stream into
overlapping 128-unit windows with stride 127, so every unit is a target exactly
once and no character is dropped.  E30 sliced at 128 and lost the tail.

Tuning (§F): 12 configurations on the 2,000-sentence dev carve-out, seed 0, two
epochs, early stopping patience 2, fixed tie-breaks.  `--tune` writes
`results/e31_tuning.json`; `--freeze-check` prints its SHA-256 and refuses to
start a primary run if it is missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

# One worker is one GPU job. Without a limit each worker builds a 64-thread
# OpenMP pool; eight of them exhaust the node's thread ulimit and unrelated
# processes fail to start. Four threads is ample because the maths is on the GPU.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_model as M  # noqa: E402
import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402

RES = ROOT / "results"
OUT = RES / "e31_run"
TUNING = RES / "e31_tuning.json"
BATCH, LR = 16, 3e-4
CLIP = 1.0

GRID = [{"dropout": d, "width": w, "weight_decay": wd}
        for d in (0.0, 0.1, 0.3) for w in (128, 256) for wd in (0.01, 0.1)]
# Fixed tie-break, stated in the prereg so it cannot be chosen after the fact:
# lower dev bits/char, then smaller width, then lower dropout, then higher wd.
TIE = lambda c, score: (round(score, 6), c["width"], c["dropout"], -c["weight_decay"])


def build(arm: str, cfg: dict, seed: int):
    torch.manual_seed(seed)
    model = M.BpeLM(vocab=1028, d=cfg["width"])
    model.dropout = nn.Dropout(cfg["dropout"])
    return model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def batches(wins, step: int, batch: int):
    idx = [(step * batch + j) % len(wins) for j in range(batch)]
    return [wins[k] for k in idx]


def forward_loss(model, tok: L.Tok, wins, device):
    width = max(len(x) for x, _c in wins)
    x = torch.full((len(wins), width), tok.index[L.PAD], dtype=torch.long, device=device)
    y = torch.full((len(wins), width), -100, dtype=torch.long, device=device)
    for k, (ids, _c) in enumerate(wins):
        x[k, :len(ids)] = torch.tensor(ids, device=device)
        y[k, :len(ids) - 1] = torch.tensor(ids[1:], device=device)
    h = model.dropout(model.tok(x[:, :-1]) + model.pos(
        torch.arange(width - 1, device=device))[None])
    mask = torch.triu(torch.full((width - 1, width - 1), float("-inf"),
                                 device=device), diagonal=1)
    for blk in model.blocks:
        h = blk(h, attn_mask=mask)
    logits = model.head(model.ln(h))
    return F.cross_entropy(logits.reshape(-1, len(tok.vocab)),
                           y[:, :width - 1].reshape(-1), ignore_index=-100)


def steps_per_epoch(wins, batch=BATCH) -> int:
    return max(1, len(wins) // batch)


def train(model, tok, wins, epochs, device, patience=2, dev_wins=None, log=True):
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=model.wd if hasattr(model, "wd") else 0.01)
    spe = steps_per_epoch(wins)
    steps = epochs * spe
    t0 = time.time()
    losses, dev_hist = [], []
    best, best_step, bad = None, 0, 0
    for step in range(steps):
        model.train()
        loss = forward_loss(model, tok, batches(wins, step, BATCH), device)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        losses.append(float(loss))
        if dev_wins is not None and (step + 1) % spe == 0:
            model.eval()
            with torch.no_grad():
                d = score(model, tok, dev_wins, device)
            dev_hist.append({"epoch": (step + 1) // spe, "dev_bpc": round(d, 4)})
            if best is None or d < best - 1e-6:
                best, best_step, bad = d, step + 1, 0
            else:
                bad += 1
                if bad >= patience:
                    if log:
                        print(f"    early stop at epoch {(step + 1) // spe}", flush=True)
                    break
        if log and (step + 1) % (5 * spe) == 0:
            print(f"    step {step + 1}/{steps} loss "
                  f"{statistics.mean(losses[-200:]):.4f} {time.time() - t0:.0f}s",
                  flush=True)
    return {"seconds": round(time.time() - t0, 1), "steps": steps,
            "steps_run": len(losses), "epochs": epochs,
            "epochs_run": round(len(losses) / spe, 2),
            "first_loss": round(statistics.mean(losses[:50]), 4),
            "last_loss": round(statistics.mean(losses[-50:]), 4),
            "dev_history": dev_hist, "best_dev_bpc": best, "best_step": best_step}


@torch.no_grad()
def score_parts(model, tok: L.Tok, wins, device, batch: int = 32) -> tuple[float, int]:
    """(nll, chars) over windows: every unit scored exactly once."""
    model.eval()
    nll = chars = 0.0
    for start in range(0, len(wins), batch):
        part = wins[start:start + batch]
        width = max(len(x) for x, _c in part)
        x = torch.full((len(part), width - 1), tok.index[L.PAD],
                       dtype=torch.long, device=device)
        for k, (ids, _c) in enumerate(part):
            x[k, :len(ids) - 1] = torch.tensor(ids[:-1], device=device)
        logp = F.log_softmax(model(x)["logits"], dim=-1)
        for k, (ids, clen) in enumerate(part):
            for t in range(len(ids) - 1):
                nll += -float(logp[k, t, ids[t + 1]])
                chars += clen[t + 1]
    return nll, int(chars)


def score(model, tok: L.Tok, wins, device, batch: int = 32) -> float:
    nll, chars = score_parts(model, tok, wins, device, batch)
    return nll / chars


@torch.no_grad()
def item_bpc(model, tok: L.Tok, words, device) -> dict:
    out = {}
    for w in words:
        ids, clen = tok.encode_word(w)
        if len(ids) < 2:
            out[w] = None
            continue
        x = torch.tensor([ids[:-1]], device=device)
        logp = F.log_softmax(model(x)["logits"], dim=-1)
        nll = sum(-float(logp[0, t, ids[t + 1]]) for t in range(len(ids) - 1))
        chars = sum(clen[1:])
        out[w] = round(nll / chars, 6) if chars else None
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` atomically: temp file beside it, fsync, rename.

    A crash, a kill, or a full filesystem leaves either the old file or no file,
    never a truncated JSON that looks like a finished run.
    """
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    try:
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


PARTS = RES / "e31_tuning_parts"


def tune_one(arm: str, idx: int) -> int:
    """One configuration of §F's fixed 12-point search, seed 0, two epochs."""
    PARTS.mkdir(parents=True, exist_ok=True)
    path = PARTS / f"{arm}_{idx}.json"
    if path.exists():
        print(f"{path.name} exists; skipping")
        return 0
    cfg = GRID[idx]
    st = L.streams()
    tok = L.Tok(arm, rng=random.Random(0))
    wins = L.windows_for(tok, st["grid"])
    dev = L.windows_for(tok, st["dev"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(arm, cfg, seed=0)
    model.wd = cfg["weight_decay"]
    t0 = time.time()
    info = train(model, tok, wins, 2, device, patience=2, dev_wins=dev, log=False)
    rec = {"arm": arm, "idx": idx, **cfg, "dev_bpc": info["best_dev_bpc"],
           "epochs_run": info["epochs_run"],
           "seconds": round(time.time() - t0, 1), "windows": len(wins)}
    path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(f"{arm} cfg{idx} {cfg} dev {rec['dev_bpc']} ({rec['seconds']}s)")
    return 0


def tune_merge() -> int:
    """Apply the frozen tie-break to whatever configurations exist."""
    table, configs = [], {}
    missing = []
    for arm in L.ARMS:
        parts = [json.loads((PARTS / f"{arm}_{i}.json").read_text(encoding="utf-8"))
                 for i in range(len(GRID)) if (PARTS / f"{arm}_{i}.json").exists()]
        table.extend(parts)
        if len(parts) < len(GRID):
            missing.append((arm, len(parts)))
            continue
        best = min(parts, key=lambda r: TIE(r, r["dev_bpc"]))
        configs[arm] = {"dropout": best["dropout"], "width": best["width"],
                        "weight_decay": best["weight_decay"],
                        "dev_bpc": best["dev_bpc"]}
    payload = {"configs": configs, "table": table, "grid": GRID,
               "missing": missing,
               "rule": "argmin dev bpc; ties by width, dropout, -weight_decay"}
    TUNING.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {TUNING.relative_to(ROOT)} sha256={sha256(TUNING)}")
    if missing:
        print(f"INCOMPLETE: {missing} — do not start primary runs")
        return 1
    for arm, cfg in configs.items():
        print(f"  {arm:<16} {cfg}")
    return 0


def tune(args) -> int:
    st = L.streams()
    cfg_used = {}
    table = []
    for arm in L.ARMS:
        tok = L.Tok(arm, rng=random.Random(0))
        grid_wins = L.windows_for(tok, st["grid"])
        dev_wins = L.windows_for(tok, st["dev"])
        best = None
        for cfg in GRID:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = build(arm, cfg, seed=0)
            model.wd = cfg["weight_decay"]
            info = train(model, tok, grid_wins, 2, device, patience=2,
                         dev_wins=dev_wins, log=False)
            row = {**cfg, "arm": arm, "dev_bpc": info["best_dev_bpc"],
                   "epochs_run": info["epochs_run"], "seconds": info["seconds"]}
            table.append(row)
            if best is None or TIE(cfg, row["dev_bpc"]) < TIE(best[0], best[1]["dev_bpc"]):
                best = (cfg, row)
            print(f"  {arm} {cfg} dev {row['dev_bpc']} ({row['seconds']}s)", flush=True)
        cfg_used[arm] = {**best[0], "dev_bpc": best[1]["dev_bpc"]}
        print(f"{arm}: selected {cfg_used[arm]}", flush=True)
    TUNING.write_text(json.dumps({"configs": cfg_used, "table": table,
                                  "grid": GRID, "rule": "argmin dev bpc; ties by "
                                  "width, dropout, -weight_decay"},
                                 indent=1) + "\n", encoding="utf-8")
    print(f"wrote {TUNING.relative_to(ROOT)} sha256={sha256(TUNING)}")
    return 0


def freeze_check() -> dict:
    if not TUNING.exists():
        raise SystemExit("no results/e31_tuning.json: tuning has not been frozen")
    cfg = json.loads(TUNING.read_text(encoding="utf-8"))["configs"]
    print(f"tuning frozen: sha256={sha256(TUNING)}")
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stream", default="grid")
    ap.add_argument("--epochs", type=int, default=0,
                    help="0 = read the frozen budget from the preregistration")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-one", action="store_true")
    ap.add_argument("--tune-merge", action="store_true")
    ap.add_argument("--cfg", type=int, default=0)
    ap.add_argument("--freeze-check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.tune:
        return tune(args)
    if args.tune_one:
        return tune_one(args.arm, args.cfg)
    if args.tune_merge:
        return tune_merge()
    if args.freeze_check:
        freeze_check()
        return 0
    if not args.arm:
        raise SystemExit("pass --arm, --tune or --freeze-check")

    cfg = freeze_check()[args.arm]
    OUT.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs or budget_from_prereg()
    tag = f"{args.arm}_s{args.seed}_{args.stream}_ep{epochs}"
    path = OUT / f"{tag}.json"
    if path.exists() and not args.force:
        print(f"{path.name} exists; skipping")
        return 0

    st = L.streams()
    rng = random.Random(args.seed)
    tok = L.Tok(args.arm, rng=rng)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_wins = L.windows_for(tok, st[args.stream], sample=True)
    model = build(args.arm, cfg, seed=args.seed)
    model.wd = cfg["weight_decay"]
    print(f"{tag}: {len(train_wins)} windows, {epochs} epochs, {device}", flush=True)
    info = train(model, tok, train_wins, epochs, device)

    split = L.build_docsplit()
    doc_items = []
    for d in split["test"]:
        n_, c_ = score_parts(model, tok, L.windows_for(tok, [d["words"]]), device)
        doc_items.append({"doc_id": d["doc_id"], "nll": n_, "chars": c_})
    nll = sum(x["nll"] for x in doc_items)
    chars = sum(x["chars"] for x in doc_items)
    old_wins = L.windows_for(tok, L.old_test_sentences())
    result = {"arm": args.arm, "seed": args.seed, "stream": args.stream,
              "epochs": epochs, "config": cfg, "train": info,
              "params": sum(p.numel() for p in model.parameters()),
              "windows": len(train_wins), "vocab": len(tok.vocab),
              "device": str(device), "torch": torch.__version__,
              "c1_doc_bpc": round(nll / chars, 4),
              "c1_doc_chars": chars, "doc_items": doc_items,
              "c1_old_bpc": round(score(model, tok, old_wins, device), 4)}
    print(f"  C1' {result['c1_doc_bpc']} old {result['c1_old_bpc']}", flush=True)

    if args.stream == "grid":
        result["b1_bpc"] = None
        result["c2_bpc"] = None
        dev = L.windows_for(tok, st["dev"])
        result["dev_bpc"] = round(score(model, tok, dev, device), 4)
    else:
        key = "recomb" if args.stream == "recomb" else "stemhold"
        items = item_bpc(model, tok, st[key + "_words"], device)
        vals = [v for v in items.values() if v is not None]
        result["b1_bpc" if key == "recomb" else "c2_bpc"] = (
            round(statistics.mean(vals), 4) if vals else None)
        result[f"{key}_per_item"] = items

    result["eval_seconds"] = round(time.time() - time.time(), 1)
    write_atomic(path, json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}", flush=True)
    return 0


def budget_from_prereg() -> int:
    text = (ROOT / "docs" / "PREREGISTRATION_E31.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("**Frozen budget:**"):
            for tok_ in line.replace("*", " ").split():
                if tok_.isdigit():
                    return int(tok_)
    raise SystemExit("preregistration has no numeric '**Frozen budget:**' line")


if __name__ == "__main__":
    raise SystemExit(main())
