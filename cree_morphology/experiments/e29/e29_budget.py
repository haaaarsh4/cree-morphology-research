"""E29: exact parameter counts and compute estimate for the planned arms.

    python cree_morphology/experiments/e29/e29_budget.py [--markdown] [--json PATH]

This instantiates the *planned* module shapes (it trains nothing) so the
budget-match tables in `docs/E29_PLAN.md` and `docs/PREREGISTRATION_E29.md` are
measured rather than arithmetic on paper.  `cree_morphology/experiments/e29/e29_model.py` instantiates the
same shapes and `tests/test_e29.py` asserts the two agree.

Reference: E28's measured BPE arm, 1,923,992 parameters (vocabulary 1,028,
d_model 188, 4 layers, context 128 units, tied embedding/output).

Units and rates
---------------
A unit ("chunk") never crosses a word, and - matching BPE, whose first piece of
a word carries the ``▁`` - the word separator is inside the word's first chunk.
Cuts are therefore of two kinds:

* **forced**: one per word end (a chunk cannot continue into the next word);
* **optional**: every other position, where the boundary head decides.

The measured forced-cut rate on `lm_train` is one cut per 8.253 characters
(1,048,555 words over 8,653,254 characters), i.e. 0.1212 cuts/char.  The rate
target for target r is therefore the optional rate ``1/r - 0.1212``, and a
*successful* rate control makes achieved characters per unit equal r (up to
word-length granularity).  At r = 8 the optional target is negative, so the arm
clamps to zero optional cuts and degenerates to whole-word units (~7.09
chars/unit) - reported, not hidden.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

REFERENCE = 1_923_992          # E28 measured, 1,028-vocab BPE shape
TOLERANCE = 0.01               # registered matched-budget band, ±1%
CHAR_EMB = 64                  # boundary-predictor width
DEC_MAX = 16                   # hard cap on characters per chunk
V_CHAR = 43                    # 38 alphabet + ▁ + <s> </s> <p> <unk>
V_DEC = 44                     # V_CHAR + <end>
V_ORACLE = 17                  # word length clipped to 16, 0 = unknown/longer
N_LAYER = 4
N_HEAD = 4
CHAR_WINDOW = 640              # shared character context, all chunk/char arms
BPE_CTX = 128                  # E28 setting; covers ~631 characters on average
E28_TRAIN_SECONDS = 517        # measured, 4,000 steps, one H100
E28_EVAL_SECONDS = 362         # measured, evaluation only
E28_EVAL_STEPS = 108_244       # measured unit predictions in the BPE evaluation

TRAIN_CHARS = 8_653_254
TRAIN_WORDS = 1_048_555
CHARS_PER_WORD = TRAIN_CHARS / TRAIN_WORDS
FORCED_CUT_RATE = 1.0 / CHARS_PER_WORD
BPE_FERTILITY = 4.93                                # E28 measured chars/piece

STEPS, BATCH = 4_000, 16
SEEDS = 10


class Block(nn.Module):
    """Pre-norm block, shape only (same construction as `TinyLM` in e28_lm.py)."""

    def __init__(self, d: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, N_HEAD, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d))


class CharEncoder(nn.Module):
    """Causal character encoder + boundary head (strictly unidirectional)."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V_CHAR, CHAR_EMB)
        self.conv1 = nn.Conv1d(CHAR_EMB, CHAR_EMB, 5)
        self.conv2 = nn.Conv1d(CHAR_EMB, CHAR_EMB, 5)
        self.head = nn.Linear(CHAR_EMB, 1)


class LengthOracle(nn.Module):
    """Control-only input feature: the true length of the current word.

    Deliberately leaky (it tells the model where the word ends before it has
    read it).  It exists to price the length information that the top-k arm
    gets for free, and it is never present in a learned arm.
    """

    def __init__(self, d: int):
        super().__init__()
        self.emb = nn.Embedding(V_ORACLE, d)


class UnitStack(nn.Module):
    """Chunk-level transformer: pooled chunk vectors in, context state out."""

    def __init__(self, d: int, ctx: int):
        super().__init__()
        self.proj = nn.Linear(CHAR_EMB, d)          # mean char state -> d_model
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(d)


class CharDecoder(nn.Module):
    """Per-chunk character decoder, one causal block over within-chunk slots.

    It replaces BPE's 1,028-way output softmax, so the chunk arms pay for the
    decoder out of the vocabulary embedding they no longer need.
    """

    def __init__(self, d: int, h: int):
        super().__init__()
        self.inp = nn.Linear(d + CHAR_EMB, h)
        self.pos = nn.Embedding(DEC_MAX + 1, h)
        self.blocks = nn.ModuleList([Block(h) for _ in range(1)])
        self.out = nn.Linear(h, V_DEC)


class CharLM(nn.Module):
    """No-chunking baseline: plain character transformer over CHAR_WINDOW chars."""

    def __init__(self, d: int, ctx: int, oracle: bool = False):
        super().__init__()
        self.tok = nn.Embedding(V_CHAR, d)
        self.pos = nn.Embedding(ctx, d)
        self.oracle = LengthOracle(d) if oracle else None
        self.blocks = nn.ModuleList([Block(d) for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V_CHAR, bias=False)
        self.head.weight = self.tok.weight


class BpeLM(nn.Module):
    """E28 shape, optionally fed the true word length as an input feature."""

    def __init__(self, vocab: int = 1028, d: int = 188, ctx: int = BPE_CTX,
                 oracle: bool = False):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.oracle = LengthOracle(d) if oracle else None
        self.blocks = nn.ModuleList([Block(d) for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def ctx_for(r: float) -> int:
    """Unit context with 12% headroom over the mean rate, rounded to 8."""
    return int(math.ceil(CHAR_WINDOW / r * 1.12 / 8.0) * 8)


def solve_decoder_width(total_without_decoder: int, target: int = REFERENCE) -> int:
    """Best decoder width h (multiple of N_HEAD) for the ±1% band."""
    best = None
    for h in range(32, 201, N_HEAD):
        total = total_without_decoder + count(CharDecoder(188, h))
        delta = (total - target) / target
        if best is None or abs(delta) < abs(best[1]):
            best = (h, delta, total)
    return best[0] if best else 0


def solve_bpe_width(vocab: int, target: int = REFERENCE) -> tuple[int, int]:
    """d_model for a BPE arm with `vocab` rows, closest to the reference total.

    d_model must be a multiple of N_HEAD.  For the Pareto variants this leaves
    gaps wider than the ±1% grid band (BPE-2048 brackets the reference at
    d=176 -> −2.2% and d=180 -> +1.7%), which the prereg states as a deviation;
    these points are not grid arms and never enter the Holm family.
    """
    best = None
    for d in range(96, 257):
        if d % N_HEAD:
            continue
        total = count(BpeLM(vocab=vocab, d=d))
        delta = abs(total - target) / target
        if best is None or delta < best[0]:
            best = (delta, d, total)
    return best[1], best[2]


# Arm schema: name -> (kind, d_model, unit_ctx, target chars/unit or None, extras)
ARMS: dict[str, tuple] = {
    # Kind: bpe | bpe_oracle | char | char_oracle | stride | chunk
    "bpe":           ("bpe",    188, BPE_CTX, None, {}),
    "bpe_lenoracle": ("bpe_oracle", 188, BPE_CTX, None, {}),
    "char":          ("char",   192, CHAR_WINDOW, 1.0, {}),
    "char_lenoracle": ("char_oracle", 192, CHAR_WINDOW, 1.0, {}),
    "stride4":       ("stride", 188, ctx_for(4.0), 4.0, {}),
    "e29_r3":        ("chunk",  188, ctx_for(3.0), 3.0, {"decode": "causal"}),
    "e29_r5":        ("chunk",  188, ctx_for(5.0), 5.0, {"decode": "causal"}),
    "e29_r8":        ("chunk",  188, ctx_for(8.0), 8.0, {"decode": "causal"}),
    "e29_topk":      ("chunk",  188, ctx_for(5.0), 5.0, {"decode": "topk"}),
    "e29_nomdl":     ("chunk",  188, ctx_for(5.0), 5.0, {"decode": "causal"}),
    "e29_frozen":    ("chunk",  188, ctx_for(5.0), 5.0, {"decode": "frozen"}),
}

PARETO = {"bpe_v512": 512, "bpe_v2048": 2048}

# Effect-floor arithmetic, registered before any run. B2's floor is the minimum
# detectable effect on 80 held-out words, rounded up. Per-item variance cannot
# size it: e29_b2_power.py shows both dictionary-free E28 LMs completing 0 of 80
# `recomb` words exactly, so the maximum-variance bound for a difference of two
# proportions is used instead.
Z_TWO_SIDED = 1.959964        # alpha = 0.05, two-sided
Z_POWER_80 = 0.841621         # 80% power
B2_ITEMS = 80                 # `recomb` held-out words
B2_OBSERVED = {"bpe": (0, 80), "morfessor": (0, 80)}   # E28, 3 seeds each


def completion_mde(n_items: int = B2_ITEMS, p: float = 0.5,
                   z_beta: float = Z_POWER_80) -> dict:
    """Minimum detectable exact-match difference for B2, and its floor.

    Var(d) = 2p(1-p) is the maximum-variance bound for two independent
    proportions; p = 0.5 maximises it.  SE = sqrt(Var/n), and the MDE at 80%
    power, two-sided alpha = 0.05, is (z_.975 + z_.80) * SE.  The registered
    floor is the MDE rounded up to a whole percentage point so it can never sit
    below the MDE.
    """
    var = 2.0 * p * (1.0 - p)
    se = math.sqrt(var / n_items)
    mde = (Z_TWO_SIDED + z_beta) * se
    return {"items": n_items, "p": p, "var_d": var, "se": round(se, 5),
            "mde": round(mde, 4), "mde_pct_points": round(100 * mde, 2),
            "floor_pct_points": math.ceil(100 * mde - 1e-9),
            "observed_exact_match": ", ".join(f"{a} {h}/{n}"
                                               for a, (h, n) in B2_OBSERVED.items())}


def optional_rate(r: float) -> float:
    """Optional-cut rate that makes achieved characters per unit equal r."""
    return max(0.0, 1.0 / r - FORCED_CUT_RATE)


def units_per_window(r: float) -> float:
    """Achieved units per 640-character window (forced cuts included)."""
    if r <= 1.0:
        return float(CHAR_WINDOW)
    return CHAR_WINDOW * (FORCED_CUT_RATE + optional_rate(r))


def achieved_chars_per_unit(r: float) -> float:
    if r <= 1.0:
        return 1.0
    return CHAR_WINDOW / units_per_window(r)


def arm_budget(kind: str, d: int, ctx: int, r: float | None) -> dict:
    if kind in ("bpe", "bpe_oracle"):
        model = BpeLM(oracle=(kind == "bpe_oracle"))
        oracle = count(model.oracle) if model.oracle else 0
        return {"d_model": d, "decoder": None, "char_encoder": 0,
                "unit_stack": count(model) - oracle, "out_head": 0,
                "oracle": oracle, "total": count(model), "vocab": 1028}
    if kind in ("char", "char_oracle"):
        model = CharLM(d, ctx, oracle=(kind == "char_oracle"))
        oracle = count(model.oracle) if model.oracle else 0
        return {"d_model": d, "decoder": None, "char_encoder": 0,
                "unit_stack": count(model) - oracle, "out_head": 0,
                "oracle": oracle, "total": count(model), "vocab": V_CHAR}
    encoder = count(CharEncoder())
    stack = count(UnitStack(d, ctx))
    # d_model is fixed at 188 (identical to BPE's) and too coarse a knob:
    # 48*d^2 moves about 2% per step of 4, so decoder width h does the matching.
    h = solve_decoder_width(encoder + stack)
    decoder = count(CharDecoder(d, h))
    total = encoder + stack + decoder
    return {"d_model": d, "decoder": h, "char_encoder": encoder,
            "unit_stack": stack, "decoder_params": decoder, "out_head": 0,
            "oracle": 0, "total": total, "vocab": V_CHAR}


def reference_bpe() -> int:
    """E28 shape recomputed from modules, to prove the 1,923,992 anchor."""
    return count(BpeLM())


def attn_flops(ctx: int, d: int, layers: int) -> float:
    """4*d FLOPs per position pair (QK^T and AV), 3x for the backward pass."""
    return 3.0 * 4.0 * ctx * ctx * d * layers * STEPS * BATCH


def arm_flops(info: dict, kind: str, ctx: int, r: float | None) -> float:
    """Training FLOPs, charged per module at that module's own width/positions."""
    seqs = BATCH * STEPS
    if kind in ("bpe", "bpe_oracle"):
        return 6.0 * info["total"] * (BPE_CTX * seqs) \
            + attn_flops(BPE_CTX, info["d_model"], N_LAYER)
    if kind in ("char", "char_oracle"):
        return 6.0 * info["total"] * (CHAR_WINDOW * seqs) \
            + attn_flops(CHAR_WINDOW, info["d_model"], N_LAYER)
    units = units_per_window(r)
    fl = 6.0 * info["unit_stack"] * (units * seqs)
    fl += attn_flops(int(math.ceil(units)), 188, N_LAYER)
    # Two causal convs, 5*64*64 MACs per char per conv, fwd+bwd ~3x.
    fl += 3.0 * 2.0 * 2.0 * (5 * CHAR_EMB * CHAR_EMB) * (CHAR_WINDOW * seqs)
    # The decoder emits every character once, plus one <end> slot per chunk.
    fl += 6.0 * info["decoder_params"] * ((CHAR_WINDOW + units) * seqs)
    return fl


def eval_prediction_steps(kind: str, r: float | None) -> float:
    """Evaluation is Python-loop bound, so cost tracks predictions, not FLOPs."""
    if kind in ("bpe", "bpe_oracle"):
        return E28_EVAL_STEPS
    if kind in ("char", "char_oracle"):
        return 243_940                    # Measured held-out characters.
    units = units_per_window(r)
    return 243_940 + units / CHAR_WINDOW * 243_940


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    assert reference_bpe() == REFERENCE, reference_bpe()
    base_flops = arm_flops({"total": REFERENCE, "d_model": 188},
                           "bpe", BPE_CTX, None)
    base_eval = eval_prediction_steps("bpe", None)

    out: dict[str, dict] = {}
    for name, (kind, d, ctx, r, extra) in ARMS.items():
        info = arm_budget(kind, d, ctx, r)
        info.update({"kind": kind, "unit_ctx": ctx, "chars_per_unit": r,
                     "decode": extra.get("decode", "-"),
                     "optional_cut_rate": round(optional_rate(r), 4)
                     if r else None,
                     "achieved_chars_per_unit": round(achieved_chars_per_unit(r), 3)
                     if r else None,
                     "delta_pct": round(100 * (info["total"] - REFERENCE)
                                        / REFERENCE, 3),
                     "units_per_step": round(units_per_window(r), 1) if r else None})
        assert abs(info["delta_pct"]) <= 100 * TOLERANCE, (name, info["delta_pct"])
        fl = arm_flops(info, kind, ctx, r)
        info["rel_flops"] = round(fl / base_flops, 3)
        info["train_seconds"] = round(E28_TRAIN_SECONDS * fl / base_flops)
        info["eval_seconds"] = round(E28_EVAL_SECONDS *
                                     eval_prediction_steps(kind, r) / base_eval)
        info["run_minutes"] = round((info["train_seconds"] + info["eval_seconds"])
                                    / 60.0, 1)
        out[name] = info

    for name, vocab in PARETO.items():
        d, total = solve_bpe_width(vocab)
        info = {"kind": "bpe", "d_model": d, "unit_ctx": BPE_CTX,
                "chars_per_unit": None, "decode": "-", "vocab": vocab,
                "unit_stack": total, "decoder": None, "char_encoder": 0,
                "out_head": 0, "oracle": 0, "total": total,
                "delta_pct": round(100 * (total - REFERENCE) / REFERENCE, 3),
                "achieved_chars_per_unit": None, "optional_cut_rate": None,
                "units_per_step": BPE_CTX}
        fl = arm_flops(info, "bpe", BPE_CTX, None)
        info["rel_flops"] = round(fl / base_flops, 3)
        info["train_seconds"] = round(E28_TRAIN_SECONDS * fl / base_flops)
        # Evaluation cost is Python-loop bound per prediction, not softmax-width
        # bound, so the vocab variants reuse the measured BPE eval time.
        info["eval_seconds"] = E28_EVAL_SECONDS
        info["run_minutes"] = round((info["train_seconds"] + info["eval_seconds"])
                                    / 60.0, 1)
        out[name] = info

    grid = [n for n in ARMS if n not in PARETO]
    grid_hours = sum(SEEDS * out[n]["run_minutes"] / 60 for n in grid)
    sanity_hours = 3 * out["bpe"]["run_minutes"] / 60
    low_data_hours = sum(3 * 3 * out[n]["run_minutes"] / 60
                         for n in ("bpe", "char", "e29_r5"))
    pareto_hours = sum(3 * out[n]["run_minutes"] / 60 for n in PARETO)
    analysis_hours = 0.8      # Bucketing, probes, OOD and throughput rescoring.
    total_hours = grid_hours + sanity_hours + low_data_hours + pareto_hours \
        + analysis_hours

    power = completion_mde()
    summary = {"b2_mde": power,
               "grid_hours": round(grid_hours, 2),
               "sanity_hours": round(sanity_hours, 2),
               "low_data_hours": round(low_data_hours, 2),
               "pareto_hours": round(pareto_hours, 2),
               "analysis_hours": analysis_hours,
               "total_hours": round(total_hours, 2),
               "wall_clock_hours_4gpu": round(total_hours / 4, 1),
               "grid_runs": len(grid) * SEEDS}

    if args.markdown:
        print("### Parameter budget\n")
        print("| arm | decode | d_model | unit ctx | chars/unit | char-enc |"
              " unit stack | decoder h (params) | oracle | total | Δ vs BPE |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name in grid:
            i = out[name]
            dec = (f"{i['decoder']} ({i['decoder_params']:,})"
                   if i.get("decoder_params") else "—")
            r = f"{i['chars_per_unit']:g}" if i["chars_per_unit"] else "—"
            print(f"| `{name}` | {i['decode']} | {i['d_model']} |"
                  f" {i['unit_ctx']} | {r} | {i['char_encoder']:,} |"
                  f" {i['unit_stack']:,} | {dec} |"
                  f" {i['oracle']:,} | **{i['total']:,}** |"
                  f" {i['delta_pct']:+.2f}% |")
        print()
        print("### Grid compute (10 seeds each)\n")
        print("| arm | rel. FLOPs | train s | eval s | min/run | GPU-h |")
        print("|---|---:|---:|---:|---:|---:|")
        for name in grid:
            i = out[name]
            print(f"| `{name}` | {i['rel_flops']:.2f} | {i['train_seconds']} |"
                  f" {i['eval_seconds']} | {i['run_minutes']} |"
                  f" {SEEDS * i['run_minutes'] / 60:.1f} |")
        print(f"| **grid total ({len(grid)} arms × {SEEDS})** | | | | |"
              f" **{grid_hours:.1f}** |")
        print()
        print("### Pareto variants (3 seeds)\n")
        print("| arm | vocab | d_model | total | Δ vs BPE | min/run | GPU-h |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name, i in ((n, out[n]) for n in PARETO):
            print(f"| `{name}` | {i['vocab']} | {i['d_model']} |"
                  f" {i['total']:,} | {i['delta_pct']:+.2f}% |"
                  f" {i['run_minutes']} | {3 * i['run_minutes'] / 60:.1f} |")
        print()
        print("### All experiments\n")
        print("| block | runs | GPU-h |")
        print("|---|---:|---:|")
        print(f"| 2M grid ({len(grid)} arms × {SEEDS} seeds) |"
              f" {len(grid) * SEEDS} | {grid_hours:.1f} |")
        print(f"| BPE reproduction, full corpus (3 seeds) | 3 |"
              f" {sanity_hours:.1f} |")
        print(f"| low-data sweep (3 arms × 3 sizes × 3 seeds) | 27 |"
              f" {low_data_hours:.1f} |")
        print(f"| Pareto BPE-512/2048 (3 seeds) | 6 | {pareto_hours:.1f} |")
        print(f"| probes, buckets, OOD, throughput | — | {analysis_hours:.1f} |")
        print(f"| **total before scaling** | {len(grid) * SEEDS + 36} |"
              f" **{total_hours:.1f}** |")
        print(f"| **wall clock on 4 H100s** | | **{total_hours / 4:.1f} h** |")
        print()
        print(f"Scaling stage is gated (§13 of the prereg): 20M and 100M for"
              f" `bpe`, `char` and the best E29 config, 3 seeds at 20M, 1 seed"
              f" for the 100M `char` arm — est. 60–75 GPU-h, quoted only if the"
              f" gate opens.")
        print()
        print("### B2 effect floor (registered)\n")
        print(f"| items | p | Var(d) | SE | MDE | floor |")
        print("|---:|---:|---:|---:|---:|---:|")
        print(f"| {power['items']} | {power['p']:.2f} | {power['var_d']:.3f} |"
              f" {power['se']:.4f} | {power['mde_pct_points']:.2f} pp |"
              f" **{power['floor_pct_points']} pp** |")
        print(f"\nObserved exact match on those items (E28, unfiltered corpus):"
              f" {power['observed_exact_match']} — degenerate variance, hence the"
              f" maximum-variance bound.\n")
        print(f"Rate check: BPE measures {BPE_FERTILITY} chars/piece;"
              f" `e29_r5` targets {achieved_chars_per_unit(5.0):.2f} chars/unit"
              f" ({100 * (achieved_chars_per_unit(5.0) / BPE_FERTILITY - 1):+.1f}%).")
    else:
        print(json.dumps(out, indent=2))
    if args.json:
        payload = {"arms": out, "summary": summary, "b2_mde": power,
                   "forced_cut_rate": round(FORCED_CUT_RATE, 4),
                   "chars_per_word": round(CHARS_PER_WORD, 3),
                   "bpe_fertility": BPE_FERTILITY}
        Path(args.json).write_text(json.dumps(payload, indent=2) + "\n",
                                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
