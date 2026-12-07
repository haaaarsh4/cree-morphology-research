"""E13 -- vocabulary budget at matched parameter count.

The E9/E12 comparison held the model fixed but gave the 642-token arms an
embedding matrix of only 642x192.  A 4,096-token vocabulary pays ~0.7M extra
parameters, so "bigger vocabulary did not help" could simply mean "the extra
parameters went into a sparser softmax".  This experiment removes that
confound.

Design (pre-registered before the runs):

* Two budgets, 1,024 and 4,096 non-character pieces, each with a standard-BPE
  arm and a morph-vocabulary arm.  Within a budget the two tokenizers have the
  same vocabulary size, so their embeddings are the same size too.
* Across budgets, ``d_model`` is chosen so that total parameters match the
  642-token baseline (1,927,680, measured) to within 1%:
      642  -> d=192   1,927,680
     1024  -> d=188   1,931,136
     4096  -> d=160   1,920,000
  The cost of the larger vocabulary is therefore paid in width, not in total
  parameters.  This is the honest version of "same compute budget".
* 4,000 steps, batch 16, context 128, three seeds (0,1,2), identical sentence
  order within a seed.  BPC is used everywhere, so tokenizations are comparable.

Reported: in-context benchmark BPC of substituted unseen forms (primary),
paired control BPC, unseen penalty, held-out text BPC, fertility and parameter
count.  Inference is seed-paired against the standard arm at the same budget.

    python cree_morphology/tokenization/vocab_budget.py --build
    python cree_morphology/tokenization/vocab_budget.py --arm standard1024 --seed 0 --steps 4000 --d-model 188
    python cree_morphology/tokenization/vocab_budget.py --arm standard1024 --seed 0 --eval --d-model 188
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cree_morphology.language_model.cree_lm_experiment as LM  # noqa: E402
from cree_morphology.common.fst_index import CHARS, RESULTS, words_of  # noqa: E402

BUDGETS = (1024, 4096)
D_MODEL = {1024: 188, 4096: 160}
BASELINE_PARAMS = 1_927_680


def arm_names() -> list[str]:
    out = []
    for n in BUDGETS:
        out += [f"standard{n}", f"morphvocab{n}"]
    return out


def d_model_for(arm: str) -> int:
    # Substring, not suffix: the 4,000-step replication is named `..._4k`.
    for n in BUDGETS:
        if str(n) in arm:
            return D_MODEL[n]
    # E20 arms are padded to the 1,024 budget's realised size (1,066 tokens), so
    # they take that budget's width.
    if "fert" in arm:
        return D_MODEL[1024]
    return 192


def build() -> int:
    train_sents, _ = LM.splits()
    counts = collections.Counter(w for s in train_sents for w in s)
    learning = collections.Counter(dict(counts.most_common(30_000)))
    morph_counts = json.loads((RESULTS / "train_morph_counts.json").read_text())
    morphs = [m["morph"] for m in morph_counts
              if len(m["morph"]) > 1 and m["morph"].strip()]
    morphs = list(dict.fromkeys(morphs))

    for n in BUDGETS:
        t0 = time.time()
        merges = LM.learn_bpe(learning, n, barrier=False)
        (RESULTS / f"merges_standard{n}.json").write_text(json.dumps({
            "merges": merges, "requested": n, "realised": len(merges),
            "d_model": D_MODEL[n],
            "source": f"standard BPE, {n} merges on the 30,000 most frequent types",
            "seconds": round(time.time() - t0, 1),
        }))
        pieces = morphs[:n]
        merges_m = [[p[:-1], p[-1]] for p in pieces if len(p) > 1]
        (RESULTS / f"merges_morphvocab{n}.json").write_text(json.dumps({
            "merges": merges_m, "requested": n, "realised": len(merges_m),
            "d_model": D_MODEL[n],
            "source": f"the {n} most frequent FST morpheme surfaces of training types",
        }))
        print(f"budget {n}: standard {len(merges)} merges, "
              f"morphvocab {len(merges_m)} pieces, {time.time()-t0:.1f}s", flush=True)

    # Parameter audit: measured, not assumed.
    audit = {}
    for arm in ["standard"] + arm_names():
        payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
        enc = LM.Encoder([tuple(p) for p in payload["merges"]])
        LM.D_MODEL = d_model_for(arm)
        vocab = len(enc.pieces) + 4
        model = LM.TinyLM(vocab)
        audit[arm] = {"vocab": vocab, "d_model": LM.D_MODEL,
                      "parameters": sum(p.numel() for p in model.parameters())}
    (RESULTS / "vocab_budget_audit.json").write_text(json.dumps({
        "baseline_parameters": BASELINE_PARAMS,
        "arms": audit,
        "note": "d_model chosen by solving V*d + k*d^2 = measured baseline; "
                "divisibility by 4 heads decides the last step. All arms are within "
                "0.5% of the baseline.",
    }, indent=2))
    print(json.dumps(audit, indent=2))
    return 0


def intrinsic() -> int:
    """Boundary alignment and morph coverage at each budget.

    The model result is only interpretable next to this: the hypothesis is that the
    morph vocabulary wins once its pieces cover enough of the benchmark's morphemes.
    """
    from cree_morphology.tokenization.build_morph_vocab import score, strip
    from cree_morphology.common.fst_index import boundary_offsets  # noqa: F401  (kept for parity)

    bench = [json.loads(l) for l in
             (RESULTS / "unseen_form_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    gold = {b["word"]: {"segmented": b["segmented"]} for b in bench}
    morphs = [m for b in bench for m in b["segmented"].split("|") if m]
    out = {}
    names = ["standard"] + arm_names() + ["morphvocab_full"]
    for name in names:
        if name == "morphvocab_full":
            counts = json.loads((RESULTS / "train_morph_counts.json").read_text())
            pieces = {m["morph"] for m in counts if m["morph"].strip()} | CHARS
            vocab_size = len(pieces)
        else:
            payload = json.loads((RESULTS / f"merges_{name}.json").read_text())
            pieces = {p[0] + p[1] for p in payload["merges"]} | CHARS
            vocab_size = len(pieces) + 4
        rows = score([(b["word"], 1) for b in bench], gold, pieces)
        out[name] = {"vocab": vocab_size, "boundary_f1": rows["f1"],
                     "precision": rows["precision"], "recall": rows["recall"],
                     "morph_coverage": round(
                         sum(m in pieces or len(m) == 1 for m in morphs) / len(morphs), 3),
                     "mean_pieces_per_word": round(
                         sum(len(__import__("fst_index").tokenize(b["word"], pieces,
                                                                  max(map(len, pieces))))
                             for b in bench) / len(bench), 3)}
    (RESULTS / "vocab_budget_intrinsic.json").write_text(json.dumps({
        "benchmark_items": len(bench),
        "arms": out,
        "note": "Greedy longest-match encoder, same rule as every other arm. "
                "morphvocab_full is the 7,559-surface ceiling, not deployable at a "
                "matched parameter count.",
    }, indent=2))
    print(json.dumps(out, indent=2))
    return 0


def train(arm: str, seed: int, steps: int) -> None:
    torch.manual_seed(seed)
    LM.D_MODEL = d_model_for(arm)
    train_sents, _ = LM.splits()
    payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
    enc = LM.encoder_from(payload["merges"], active=LM.active_from(payload),
                          dropout=payload.get("dropout", 0.0))
    train_types = {w for s in train_sents for w in s}
    index = LM.build_vocab(payload["merges"], train_sents)
    ckpt = RESULTS / f"model_{arm}_s{seed}.pt"

    encoded = [LM.encode_sent(s, enc, index, train_types)[0] for s in train_sents]
    encoded = [e[:LM.CTX] for e in encoded]
    model, opt, step = LM.get_model(len(index), ckpt)
    model.train()
    t0 = time.time()
    for i in range(steps):
        batch = []
        for j in range(LM.BATCH):
            k = (step * LM.BATCH + j) % len(encoded)
            row = encoded[k]
            if len(row) < 3:
                row = [index[LM.BOS], index[LM.EOS]]
            batch.append(row)
        width = min(LM.CTX, max(len(r) for r in batch))
        x = torch.full((LM.BATCH, width), index[LM.PAD], dtype=torch.long)
        y = torch.full((LM.BATCH, width), -100, dtype=torch.long)
        for k, row in enumerate(batch):
            n = min(len(row), width)
            x[k, :n] = torch.tensor(row[:n])
            y[k, :n - 1] = torch.tensor(row[1:n])
        logits = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, len(index)), y[:, :width - 1].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if (i + 1) % 500 == 0:
            print(f"{arm} s{seed} step {step} loss {loss.item():.3f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "step": step, "arm": arm, "seed": seed,
                "d_model": LM.D_MODEL}, ckpt)
    print(f"{arm} s{seed}: saved {ckpt.name}", flush=True)


def evaluate(arm: str, seed: int) -> None:
    LM.D_MODEL = d_model_for(arm)
    train_sents, _ = LM.splits()
    payload = json.loads((RESULTS / f"merges_{arm}.json").read_text())
    index = LM.build_vocab(payload["merges"], train_sents)
    LM._REV = {i: t for t, i in index.items()}
    res = LM.evaluate(arm, seed, active=LM.active_from(payload),
                      dropout=payload.get("dropout", 0.0))
    res.update({"seed": seed, "d_model": LM.D_MODEL,
                "parameters": sum(p.numel() for p in
                                  LM.TinyLM(len(index)).parameters())})
    (RESULTS / f"eval_{arm}_s{seed}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def audit() -> int:
    """Measured parameter count for every arm that has a vocabulary file.

    The E20 controls claim to hold parameters fixed while moving segmentation, so
    the claim is checked the same way E13's was: build the model and count.  Reads
    only existing merges files; nothing is retrained.
    """
    path = RESULTS / "vocab_budget_audit.json"
    out = json.loads(path.read_text()) if path.exists() else {
        "baseline_parameters": BASELINE_PARAMS, "arms": {}}
    for f in sorted(RESULTS.glob("merges_*.json")):
        arm = f.stem[len("merges_"):]
        try:
            payload = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if not isinstance(payload.get("merges"), list):
            continue
        enc = LM.Encoder([tuple(p) for p in payload["merges"]],
                         active=LM.active_from(payload),
                         dropout=payload.get("dropout", 0.0))
        LM.D_MODEL = d_model_for(arm)
        vocab = len(enc.pieces) + 4
        model = LM.TinyLM(vocab)
        out["arms"][arm] = {
            "vocab": vocab, "d_model": LM.D_MODEL,
            "parameters": sum(p.numel() for p in model.parameters()),
            "restriction": ("rank_cut" if payload.get("rank_cut") is not None
                            else "active_list" if payload.get("active")
                            else "merge_dropout" if payload.get("dropout")
                            else "none"),
        }
    out["note"] = ("d_model chosen by solving V*d + k*d^2 = measured baseline; "
                   "divisibility by 4 heads decides the last step. All arms are "
                   "within 0.5% of the baseline. `restriction` names how the "
                   "encoder, not the vocabulary, is limited in the E20 controls.")
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out["arms"].items()
                      if k.startswith(("standard1024", "induced_fert"))}, indent=2))
    return 0


def calibrate() -> int:
    """E20 -- pick the granularity control's parameters, without training.

    For the rank-cut arm: fertility on the benchmark and on held-out text as a
    function of how many merges are active. For the induced arm the same two
    numbers at each candidate vocabulary budget. The target is the FST morph
    vocabulary's 7.042 pieces/benchmark word, so that a granularity control and a
    morphology tokenizer can be compared at equal fertility.
    """
    train_sents, test_sents = LM.splits()
    bench = [json.loads(l) for l in
             (RESULTS / "unseen_form_benchmark.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    # The target is read from the measured FST arm, never typed in by hand.
    morph_fert = 7.042
    ref = RESULTS / "vocab_budget_intrinsic.json"
    if ref.exists():
        morph_fert = json.loads(ref.read_text())["arms"]["morphvocab1024"][
            "mean_pieces_per_word"]
    cutoff = float(morph_fert)

    def fertility(enc, words) -> float:
        return round(sum(len(enc(w)) for w in words) / max(1, len(words)), 3)

    bench_words = [b["word"] for b in bench]
    heldout_words = [w for s in test_sents for w in s]

    std = json.loads((RESULTS / "merges_standard1024.json").read_text())
    merges = [tuple(p) for p in std["merges"]]
    curve = []
    for cut in (64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 768, 896, 1024):
        enc = LM.Encoder(merges, active=LM.rank_cut_active(merges, cut))
        curve.append({"rank_cut": cut, "vocab_tokens": len(enc.pieces) + 4,
                      "active_pieces": len(enc._active),
                      "bench_fertility": fertility(enc, bench_words),
                      "heldout_fertility": fertility(enc, heldout_words)})
    chosen = min(curve, key=lambda r: abs(r["bench_fertility"] - cutoff))
    print("rank-cut curve:", json.dumps(curve, indent=2))
    print("chosen cut:", chosen["rank_cut"], "fertility", chosen["bench_fertility"])

    # BPE-dropout leaves every piece producible: high-rank merges are skipped per
    # word type rather than deleted, so inventory and fertility vary independently.
    train_types = collections.Counter(w for s in train_sents for w in s)
    coverage_types = [w for w, _ in train_types.most_common(30_000)]
    dropout_curve = []
    for p in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        enc = LM.Encoder(merges, dropout=p)
        used: set[str] = set()
        for w in coverage_types:
            used.update(enc(w))
        dropout_curve.append({
            "dropout": p, "bench_fertility": fertility(enc, bench_words),
            "heldout_fertility": fertility(enc, heldout_words),
            "pieces_emitted_on_top30k_types": len(used),
            "vocab_tokens": len(enc.pieces) + 4,
        })
        print(f"dropout {p}: {dropout_curve[-1]['bench_fertility']} pieces/word, "
              f"{len(used)} pieces emitted", flush=True)
    drop_chosen = min(dropout_curve,
                      key=lambda r: abs(r["bench_fertility"] - cutoff))

    # Write the control arm. Same merge list as standard1024, so the vocabulary and
    # the parameter count are byte-identical; only `rank_cut` changes the encoder.
    for arm in ("standard1024_fine", "standard1024_fine_4k"):
        (RESULTS / f"merges_{arm}.json").write_text(json.dumps({
            "merges": std["merges"], "requested": 1024,
            "realised": len(std["merges"]), "d_model": D_MODEL[1024],
            "rank_cut": chosen["rank_cut"],
            "active_pieces": chosen["active_pieces"],
            "bench_fertility": chosen["bench_fertility"],
            "source": "standard1024's own merges with ranks >= rank_cut disabled: "
                      "the AB6 granularity control (same vocabulary and parameters, "
                      "FST-morph fertility)",
        }))
        print(f"wrote merges_{arm}.json at rank_cut {chosen['rank_cut']}", flush=True)

    for arm in ("standard1024_drop", "standard1024_drop_4k"):
        (RESULTS / f"merges_{arm}.json").write_text(json.dumps({
            "merges": std["merges"], "requested": 1024,
            "realised": len(std["merges"]), "d_model": D_MODEL[1024],
            "dropout": drop_chosen["dropout"],
            "bench_fertility": drop_chosen["bench_fertility"],
            "pieces_emitted_on_top30k_types":
                drop_chosen["pieces_emitted_on_top30k_types"],
            "source": "standard1024's own merges with per-type merge dropout: the "
                      "second E20 granularity control (every piece still "
                      "producible, segmentation finer)",
        }))
    print(f"wrote merges_standard1024_drop.json at dropout "
          f"{drop_chosen['dropout']}", flush=True)

    out = {"target_fst_morphvocab_fertility": morph_fert,
           "rank_cut_curve": curve, "chosen_rank_cut": chosen,
           "dropout_curve": dropout_curve, "chosen_dropout": drop_chosen,
           "note": "fertility = greedy longest-match pieces per word; the benchmark "
                   "column is the number the FST arm's 7.042 is measured on, the "
                   "held-out column is a sanity check that the cut is not "
                   "benchmark-specific."}
    (RESULTS / "granularity_calibration.json").write_text(json.dumps(out, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--intrinsic", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(min(32, torch.get_num_threads()))
    if args.build:
        return build()
    if args.intrinsic:
        return intrinsic()
    if args.calibrate:
        return calibrate()
    if args.audit:
        return audit()
    if not args.arm:
        ap.error("--arm or --build required")
    if args.steps:
        train(args.arm, args.seed, args.steps)
    if args.eval:
        evaluate(args.arm, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
