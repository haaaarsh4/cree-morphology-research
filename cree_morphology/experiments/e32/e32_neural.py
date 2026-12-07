"""E32: one run: train an arm, score C1′, per-word NLL, KN interpolation.

    python cree_morphology/experiments/e32/e32_neural.py --arm bpe_morphpos --seed 0 --stream grid
    python cree_morphology/experiments/e32/e32_neural.py --tune-one --arm bpe --cfg 3
    python cree_morphology/experiments/e32/e32_neural.py --tune-merge

Protocol (frozen in `docs/PREREGISTRATION_E32.md`): 8 epochs, 1,024 pieces,
E31's document-disjoint split and no-truncation windows.  Every run stores
per-document NLL (for the document bootstrap) and per-word NLL (the split E31
could not compute), plus the KN⊕neural interpolation at the dev-chosen λ.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cree_morphology.experiments.e29.e29_arch as A  # noqa: E402
import cree_morphology.experiments.e29.e29_model as M  # noqa: E402
import cree_morphology.experiments.e31.e31_lib as L  # noqa: E402
import cree_morphology.experiments.e32.e32_lib as E  # noqa: E402

RES = ROOT / "results"
OUT = RES / "e32_run"
PARTS = RES / "e32_tuning_parts"
TUNING = RES / "e32_tuning.json"
PREREG = ROOT / "docs" / "PREREGISTRATION_E32.md"
BATCH, LR, CLIP = 16, 3e-4, 1.0
LOG2E = E.LOG2E
ORDERS = (3, 4, 5, 6, 7)

# §E, frozen: 12 configurations, same for every tuned arm.
GRID = [{"dropout": d, "width": w, "weight_decay": wd}
        for d in (0.0, 0.1, 0.3) for w in (128, 256) for wd in (0.01, 0.1)]
TIE = lambda c, score: (round(score, 6), c["width"], c["dropout"],
                        -c["weight_decay"])
FIXED = {"width": 128, "dropout": 0.1, "weight_decay": 0.1}


def budget() -> int:
    for line in PREREG.read_text(encoding="utf-8").splitlines():
        if line.startswith("**Frozen budget:**"):
            for tok in line.replace("*", " ").split():
                if tok.isdigit():
                    return int(tok)
    raise SystemExit("no numeric Frozen budget line in the E32 prereg")


def make_batch(part, tok, device):
    width = max(len(w[0]) for w in part)
    u = torch.full((len(part), width), tok.index[L.PAD], dtype=torch.long,
                   device=device)
    p = torch.full_like(u, E.SPECIAL_POS)
    a = torch.full_like(u, -100)
    c = torch.zeros((len(part), width), device=device)
    for k, (ids, chars, pos, aux) in enumerate(part):
        u[k, :len(ids)] = torch.tensor(ids, device=device)
        p[k, :len(pos)] = torch.tensor(pos, device=device)
        a[k, :len(aux)] = torch.tensor(aux, device=device)
        c[k, :len(chars)] = torch.tensor(chars, device=device)
    return u, p, a, c


def batches(wins, step, batch=BATCH):
    return [wins[(step * batch + j) % len(wins)] for j in range(batch)]


def step_loss(model, tok, part, device):
    u, p, a, _c = make_batch(part, tok, device)
    nll, h = E.lm_nll(model, u, p)
    loss = nll.mean()
    aux_loss = None
    if getattr(model, "aux_head", None) is not None:
        al = model.aux_head(h)[:, :-1, 0]
        lab = a[:, 1:].float()
        valid = lab >= 0
        if bool(valid.any()):
            aux_loss = F.binary_cross_entropy_with_logits(
                al[valid], lab[valid])
            loss = loss + 0.1 * aux_loss
    return loss, (float(aux_loss) if aux_loss is not None else None)


def train(model, tok, wins, epochs, device, patience=None, dev_wins=None,
          log=True, seed=0, stream="grid", sample_train=False, sent_stream=None):
    opt = torch.optim.AdamW(model.parameters(), lr=LR,
                            weight_decay=getattr(model, "wd", 0.01))
    t0 = time.time()
    spe = max(1, len(wins) // BATCH)
    losses, dev_hist = [], []
    best, bad, best_ep, resume = None, 0, 0, None
    keep_best = patience is not None
    for ep in range(epochs):
        if sample_train:
            rng = random.Random(seed * 1000 + ep)
            tok.rng = rng
            fresh = []
            for words in sent_stream:
                ids, chars, pos, aux = tok.encode_full(
                    words, sample=True, rng=rng)
                fresh.extend(E.windows(ids, chars, pos, aux))
            wins = fresh
        for step in range(spe):
            model.train()
            loss, _aux = step_loss(model, tok, batches(wins, step), device)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            losses.append(float(loss))
        # Epoch boundary
        if dev_wins is not None:
            model.eval()
            with torch.no_grad():
                d = score_windows(model, tok, dev_wins, device)
            dev_hist.append({"epoch": ep + 1, "dev_bpc": round(d, 4)})
            if log:
                print(f"    epoch {ep + 1} loss {statistics.mean(losses[-spe:]):.4f} "
                      f"dev {d:.4f} {time.time() - t0:.0f}s", flush=True)
            if best is None or d < best - 1e-6:
                best, best_ep, bad = d, ep + 1, 0
                if keep_best:
                    resume = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            else:
                bad += 1
                if patience is not None and bad >= patience and ep + 1 >= 3:
                    if log:
                        print(f"    early stop at epoch {ep + 1}", flush=True)
                    break
    span = time.time() - t0
    if resume is not None:
        model.load_state_dict(resume)
    return {"seconds": round(span, 1), "epochs": epochs,
            "epochs_run": len(dev_hist) or epochs,
            "first_loss": round(statistics.mean(losses[:50]), 4),
            "last_loss": round(statistics.mean(losses[-50:]), 4),
            "dev_history": dev_hist, "best_dev_bpc": best, "best_epoch": best_ep}


@torch.no_grad()
def score_windows(model, tok, wins, device, batch=32) -> float:
    nll = chars = 0.0
    for start in range(0, len(wins), batch):
        part = wins[start:start + batch]
        u, p, _a, _c = make_batch(part, tok, device)
        n, _h = E.lm_nll(model, u, p)
        for k, (ids, ch, _p, _au) in enumerate(part):
            for j in range(len(ids) - 1):
                nll += float(n[k, j])
                chars += ch[j + 1]
    return nll / chars * LOG2E


# KN n-gram, for the interpolation at scoring
def kn_fit(tok, sents):
    seqs = [tok.encode(s, index=tok.index)[0][:-1] for s in sents]
    return A.KNLM(order=max(ORDERS), vocab=len(tok.vocab)).fit(seqs)


def kn_view(lm, order):
    v = A.KNLM(order=order, discount=lm.discount, vocab=lm.vocab)
    v.counts, v.totals, v._types = lm.counts, lm.totals, lm._types
    return v


def kn_arrays(tok, lm, words) -> list[float]:
    """log p of each target the neural scorer also predicts, in the same order.

    `encode_word_seq` has no BOS/EOS, while the neural stream is BOS + seq +
    EOS with targets seq + EOS.  The first SPACE is therefore predicted from an
    empty history, so the two arrays line up element for element.
    """
    ids, _c = tok.encode_word_seq(words)
    seq = list(ids)
    out, hist = [], lm.order - 1
    out.append(lm.logp((), seq[0]))
    for t in range(1, len(seq)):
        out.append(lm.logp(tuple(seq[max(0, t - hist):t]), seq[t]))
    out.append(lm.logp(tuple(seq[-hist:]), tok.index[L.EOS]))
    return out


def mix(logp_n, logp_k, lam):
    if lam <= 0:
        return logp_k
    if lam >= 1:
        return logp_n
    a, b = math.log(lam), math.log(1 - lam)
    return [max(x, y) + math.log(math.exp(x - max(x, y))
                                 + math.exp(y - max(x, y)))
            for x, y in ((a + p, b + q) for p, q in zip(logp_n, logp_k))]


def pick_lambda(logp_n, chars, logp_k):
    best = None
    for i in range(11):
        lam = i / 10
        m = mix(logp_n, logp_k, lam)
        bpc = -sum(m) / sum(chars) * LOG2E
        if best is None or bpc < best[1] - 1e-9:
            best = (lam, round(bpc, 4))
    return best


# marginal likelihood (P4), word-level and canonically conditioned
@torch.no_grad()
def marginal_sentence(model, tok, words, device, seed, idx):
    """−log Σ_k w_k p_LM(seg_k) for each word, context = canonical prefix."""
    logp_morf = tok.morf_logp
    ids, chars, pos, aux = tok.encode_full(words)
    space = tok.index[L.SPACE]
    starts = [j for j, u in enumerate(ids[1:]) if u == space]
    rng = random.Random(f"{seed}:{idx}")
    nll_tot, char_tot = 0.0, 0.0
    skipped = 0
    for w, s in zip(words, starts):
        ctx = ids[:s]                     # units before the word's <space>
        ctx_pos = pos[:s]
        segs = [E.sample_seg(w, logp_morf, E.ALPHA_SAMPLE, rng)
                for _ in range(E.K_MARGINAL)]
        longest = max(len(seg) for seg in segs)
        if longest + 2 > L.CTX:           # a word wider than the context
            skipped += 1                  # contributes no nll and no chars
            continue
        keep = L.CTX - (longest + 2)      # targets = <space> + pieces
        if keep < len(ctx):
            ctx, ctx_pos = ctx[-keep:], ctx_pos[-keep:]
        rows, row_pos, tgt = [], [], []
        for seg in segs:
            p_ids = [tok.index.get(p, tok.index[L.SPACE]) for p in seg]
            cls, _lab = tok.side(w, seg)
            targets = [space] + p_ids
            rows.append(ctx + targets)
            row_pos.append(ctx_pos + [E.SPECIAL_POS] + cls)
            tgt.append(targets)
        width = max(len(r) for r in rows)
        u = torch.full((len(rows), width), tok.index[L.PAD], dtype=torch.long,
                       device=device)
        p = torch.full_like(u, E.SPECIAL_POS)
        for k, (r, rp) in enumerate(zip(rows, row_pos)):
            u[k, :len(r)] = torch.tensor(r, device=device)
            p[k, :len(rp)] = torch.tensor(rp, device=device)
        n, _h = E.lm_nll(model, u, p)
        lps = []
        logz = E.lattice_logz(w, logp_morf, E.ALPHA_SAMPLE)
        for k, targets in enumerate(tgt):
            seg = segs[k]
            sp = E.seg_score(seg, logp_morf)
            if not math.isfinite(sp):      # sampler fell back to characters
                continue                   # p(seg) = 0: contributes nothing
            off = len(ctx)
            lp = -sum(float(n[k, off - 1 + j]) for j in range(len(targets)))
            lq = E.ALPHA_SAMPLE * sp - logz
            lps.append((sp - lq) + lp)
        if not lps:                        # no valid sample: canonical path
            seg = tok.pieces(w)
            p_ids = [tok.index.get(p, tok.index[L.SPACE]) for p in seg]
            u = torch.tensor([ctx + [space] + p_ids], device=device)
            n2, _h = E.lm_nll(model, u, None)
            lps = [-sum(float(n2[0, len(ctx) - 1 + j])
                        for j in range(len(p_ids) + 1))]
        mx = max(lps)
        marg = mx + math.log(sum(math.exp(x - mx) for x in lps)) - math.log(len(lps))
        nll_tot += -marg
        char_tot += len(w) + 1           # the <space> target is scored too
    return nll_tot, int(char_tot), skipped


def evaluate(model, tok, device, split, st, seed):
    test = split["test"]
    doc_items, word_items = [], {}
    logp_all, char_all = [], []
    for i, d in enumerate(test):
        lp, ch, spans = E.score_stream(model, tok, d["words"], device)
        nll = -sum(lp)
        doc_items.append({"doc_id": d["doc_id"], "nll": nll, "chars": sum(ch)})
        logp_all.extend(lp)
        char_all.extend(ch)
        wb = E.word_bpc(lp, ch, spans)
        for w, v in zip(d["words"], wb):
            e = word_items.setdefault(w, {"nll": 0.0, "chars": 0})
            if v is not None:
                e["nll"] += v * (len(w) + 1) / LOG2E
                e["chars"] += len(w) + 1
    c1 = -sum(logp_all) / sum(char_all) * LOG2E

    dev = st["dev"]
    dev_logp, dev_chars = [], []
    for d in dev:
        lp, ch, _sp = E.score_stream(model, tok, d, device)
        dev_logp.extend(lp)
        dev_chars.extend(ch)
    dev_bpc = -sum(dev_logp) / sum(dev_chars) * LOG2E

    kn = kn_fit(tok, st["grid"])
    scan = {}
    for o in ORDERS:
        v = kn_view(kn, o)
        scan[o] = round(score_kn(tok, v, dev), 4)
    order = min(scan, key=lambda k: scan[k])
    knb = kn_view(kn, order)

    dev_k = [x for d in dev for x in kn_arrays(tok, knb, d)]
    lam, dev_interp = pick_lambda(dev_logp, dev_chars, dev_k)
    test_k = [x for d in test for x in kn_arrays(tok, knb, d["words"])]
    assert len(test_k) == len(logp_all), (len(test_k), len(logp_all))
    kn_only = -sum(test_k) / sum(char_all) * LOG2E
    interp = -sum(mix(logp_all, test_k, lam)) / sum(char_all) * LOG2E

    old = L.old_test_sentences()
    old_nll = old_ch = 0.0
    for words in old:
        lp, ch, _s = E.score_stream(model, tok, words, device)
        old_nll += -sum(lp)
        old_ch += sum(ch)

    # per-word view for the diagnosis: nll/chars are stored as bits-weighted sums
    word_out = {w: {"nll": round(e["nll"], 4), "chars": e["chars"]}
                for w, e in word_items.items()}
    return {"c1_doc_bpc": round(c1, 4), "c1_doc_chars": int(sum(char_all)),
            "doc_items": doc_items, "word_items": word_out,
            "dev_bpc": round(dev_bpc, 4),
            "kn_orders": {str(k): v for k, v in scan.items()},
            "kn_order": order, "lam": lam, "c1_interp": round(interp, 4),
            "c1_kn": round(kn_only, 4), "c1_old_bpc": round(old_nll / old_ch * LOG2E, 4),
            "eval_logp": None}


def score_kn(tok, lm, sents) -> float:
    nll = chars = 0.0
    hist = lm.order - 1
    for words in sents:
        ids, clen = tok.encode_word_seq(words)
        for t in range(1, len(ids)):
            nll += -lm.logp(tuple(ids[max(0, t - hist):t]), ids[t])
            chars += clen[t]
    return nll / chars


# tuning and main
def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def configs() -> dict:
    tuning = json.loads(TUNING.read_text())["configs"]
    out = {}
    for arm in E.ARMS:
        out[arm] = dict(FIXED) if E.ARMS[arm].get("fixed") else tuning[arm]
        out[arm].setdefault("dev_bpc", None)
    # the two marginal arms share one configuration by registration
    out["morf_marg_is"] = out["morf_samp_bestpath"]
    return out


def tune_one(arm, idx) -> int:
    PARTS.mkdir(parents=True, exist_ok=True)
    path = PARTS / f"{arm}_{idx}.json"
    if path.exists():
        print(f"{path.name} exists; skipping")
        return 0
    cfg = GRID[idx]
    st = L.streams()
    tok = E.Tok(arm, rng=random.Random(0))
    dev = E.windows_for(tok, st["dev"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E.build(arm, cfg, 0, tok).to(device)
    model.wd = cfg["weight_decay"]
    t0 = time.time()
    info = train(model, tok, E.windows_for(tok, st["grid"]), 2, device,
                 patience=2, dev_wins=dev, log=False, seed=0)
    rec = {"arm": arm, "idx": idx, **cfg, "dev_bpc": info["best_dev_bpc"],
           "epochs_run": info["epochs_run"], "seconds": round(time.time() - t0, 1)}
    path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(f"{arm} cfg{idx} {cfg} dev {rec['dev_bpc']} ({rec['seconds']}s)")
    return 0


def tune_merge() -> int:
    table, configs_, missing = [], {}, []
    for arm in E.ARMS:
        if E.ARMS[arm].get("fixed"):
            continue
        if arm == "morf_marg_is":          # shares morf_samp_bestpath's config
            continue
        parts = [json.loads((PARTS / f"{arm}_{i}.json").read_text())
                 for i in range(len(GRID)) if (PARTS / f"{arm}_{i}.json").exists()]
        table.extend(parts)
        if len(parts) < len(GRID):
            missing.append((arm, len(parts)))
            continue
        best = min(parts, key=lambda r: TIE(r, r["dev_bpc"]))
        configs_[arm] = {"dropout": best["dropout"], "width": best["width"],
                         "weight_decay": best["weight_decay"],
                         "dev_bpc": best["dev_bpc"]}
    if "morf_samp_bestpath" in configs_:
        configs_["morf_marg_is"] = dict(configs_["morf_samp_bestpath"])
    payload = {"configs": configs_, "table": table, "grid": GRID,
               "missing": missing,
               "rule": "argmin dev bpc; ties by width, dropout, -weight_decay",
               "frozen": json.loads((RES / "e32_tuning_meta.json").read_text())
               if (RES / "e32_tuning_meta.json").exists() else {}}
    TUNING.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {TUNING} missing={missing}")
    return 0 if not missing else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stream", default="grid")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--tune-one", action="store_true")
    ap.add_argument("--tune-merge", action="store_true")
    ap.add_argument("--cfg", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch, fixed config, results/e32_smoke; no test claim")
    args = ap.parse_args()
    if args.tune_one:
        return tune_one(args.arm, args.cfg)
    if args.tune_merge:
        return tune_merge()
    if args.smoke:
        cfg = dict(FIXED)
        epochs = 1
        out_dir = RES / "e32_smoke"
    else:
        if not TUNING.exists():
            raise SystemExit("no results/e32_tuning.json — tuning is not frozen")
        cfg = configs()[args.arm]
        epochs = args.epochs or budget()
        out_dir = OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.arm}_s{args.seed}_{args.stream}_ep{epochs}"
    path = out_dir / f"{tag}.json"
    if path.exists() and not args.force:
        print(f"{path.name} exists; skipping")
        return 0

    st = L.streams()
    split = L.build_docsplit()
    rng = random.Random(args.seed)
    tok = E.Tok(args.arm, rng=rng)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E.build(args.arm, cfg, args.seed, tok).to(device)
    model.wd = cfg["weight_decay"]
    src = st[args.stream]
    wins = E.windows_for(tok, src)
    print(f"{tag}: {len(wins)} windows, {epochs} epochs, {device}", flush=True)
    t0 = time.time()
    info = train(model, tok, wins, epochs, device,
                 patience=1 if E.ARMS[args.arm].get("fixed") else None,
                 dev_wins=E.windows_for(tok, st["dev"]),
                 seed=args.seed, stream=args.stream,
                 sample_train=bool(E.ARMS[args.arm].get("sample_train")),
                 sent_stream=src)

    if E.ARMS[args.arm].get("marginal"):
        nll = chars = 0.0
        skip_total = 0
        doc_items = []
        for i, d in enumerate(split["test"]):
            n_, c_, skipped = marginal_sentence(model, tok, d["words"], device,
                                                args.seed, i)
            nll += n_
            chars += c_
            skip_total += skipped
            doc_items.append({"doc_id": d["doc_id"], "nll": n_, "chars": c_})
        ev = {"c1_doc_bpc": round(nll / chars * LOG2E, 4),
              "c1_doc_chars": int(chars), "doc_items": doc_items,
              "dev_bpc": None, "c1_interp": None, "lam": None,
              "kn_order": None, "kn_orders": {}, "c1_old_bpc": None,
              "word_items": {}, "marginal": True,
              "skipped_long_words": skip_total}
    else:
        ev = evaluate(model, tok, device, split, st, args.seed)

    result = {"arm": args.arm, "seed": args.seed, "stream": args.stream,
              "epochs": epochs, "config": cfg, "train": info,
              "params": sum(p.numel() for p in model.parameters()),
              "windows": len(wins), "vocab": len(tok.vocab),
              "device": str(device), "torch": torch.__version__,
              **ev, "seconds": round(time.time() - t0, 1)}
    print(f"  C1' {result['c1_doc_bpc']} interp {result.get('c1_interp')} "
          f"lam {result.get('lam')}", flush=True)
    write_atomic(path, json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
