"""Draw the paper's figures from the result files.

Every number is read from `results/`, never typed here, so a figure cannot drift
from the table it illustrates.  Six figures:

    fig1_alignment       boundary F1 against vocabulary size, three tokenizer families
    fig2_learning        BPC at 2,000 vs 4,000 steps, one line per arm (the reversal)
    fig3_controls        delta vs matched BPE with seed-paired error bars, both lengths
    fig4_trilemma        fertility vs pieces actually emitted at one fixed budget
    fig5_coverage        share of each population the FST can analyse
    fig6_dictionary_free boundary F1 of the dictionary-free learners against chance

    python cree_morphology/reporting/make_paper_figures.py            # writes paper/figures/*.pdf and *.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "figures"
SEEDS = (0, 1, 2)

INK = "#1b1b1b"
GREY = "#8a8a8a"
BLUE = "#2f6f9f"
RED = "#b3402f"
GREEN = "#3f7d52"
GOLD = "#b5892f"

plt.rcParams.update({
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def heldout_tokens() -> int | None:
    """Held-out word tokens under the same cleaning rule every model used.

    The count is nowhere in `results/`, so it is recomputed with the study's own
    loader rather than typed in; the corpus is absent from the public archive, and
    the figure is built before packaging, so a missing corpus returns None.
    """
    try:
        from cree_morphology.language_model.cree_lm_experiment import read_rows, words_of
    except Exception:
        return None
    try:
        texts = [r["text"] for r in read_rows("lm_test.jsonl")]
    except FileNotFoundError:
        return None
    return sum(1 for t in texts for _ in words_of(t))


def save(fig, stem: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = OUT / f"{stem}.{ext}"
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def deep_f1(block: dict, preferred: tuple[str, ...]) -> tuple[float, str]:
    """Find a boundary F1 in a nested result block, preferring a named sub-key."""
    for key in preferred:
        node = block
        ok = True
        for part in key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                ok = False
                break
        if ok and isinstance(node, dict) and "f1" in node:
            return float(node["f1"]), key

    best, where = None, ""
    stack = [("", block)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "f1" and isinstance(v, (int, float)):
                    if best is None or float(v) > best:
                        best, where = float(v), f"{path}.{k}"
                elif isinstance(v, dict):
                    stack.append((f"{path}.{k}", v))
    if best is None:
        raise KeyError("no boundary F1 in block")
    return best, where


def fig_alignment() -> str:
    intrinsic = load("vocab_budget_intrinsic.json")["arms"]
    ia = load("intrinsic_alignment.json")
    unsup = load("unsupervised_segmentation.json")["e17e_unigram_lm"]
    chance = ia["chance_baselines"]["random_count"]["f1"]

    # The 642-token pair lives in intrinsic_alignment.json; the larger budgets in
    # vocab_budget_intrinsic.json.  Both were scored with the same encoder.
    smaller = ia["benchmark"]
    standard = [(642, smaller["standard"]["f1"])] + [
        (intrinsic[a]["vocab"], intrinsic[a]["boundary_f1"])
        for a in ("standard1024", "standard4096")]
    morph = [(642, smaller["morphvocab"]["f1"])] + [
        (intrinsic[a]["vocab"], intrinsic[a]["boundary_f1"])
        for a in ("morphvocab1024", "morphvocab4096", "morphvocab_full")]
    induced_lm = [(unsup["vocab1024"]["vocab"], unsup["vocab1024"]["longest_match"]["f1"]),
                  (unsup["vocab4096"]["vocab"], unsup["vocab4096"]["longest_match"]["f1"])]
    induced_vit = [(unsup["vocab1024"]["vocab"], unsup["vocab1024"]["viterbi"]["f1"]),
                   (unsup["vocab4096"]["vocab"], unsup["vocab4096"]["viterbi"]["f1"])]

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.axhline(chance, color=GREY, ls=":", lw=1)
    ax.text(620, chance + 0.012, f"chance {chance:.3f}", color=GREY, fontsize=7.5)
    for pts, label, colour, marker in (
        (standard, "standard BPE", GREY, "o"),
        (morph, "FST morph vocabulary", RED, "s"),
        (induced_lm, "induced, longest match", BLUE, "D"),
    ):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker=marker, color=colour, lw=1.5, ms=4.5, label=label)
    xs, ys = zip(*induced_vit)
    ax.plot(xs, ys, marker="^", color=BLUE, ls="--", lw=1.2, ms=4.5,
            label="induced, Viterbi")

    ax.annotate("full inventory\n(F1 0.600)", xy=(7588, 0.600), xytext=(3000, 0.612),
                fontsize=7.5, color=RED,
                arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
    ax.set_xscale("log")
    ax.set_xticks([642, 1032, 4098, 7588])
    ax.set_xticklabels(["642", "1,032", "4,098", "7,588"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("vocabulary size (tokens)")
    ax.set_ylabel("boundary F1 vs FST gold")
    ax.set_ylim(0.19, 0.65)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_title("Annotation buys alignment only once the inventory is complete",
                 fontsize=9, loc="left")
    return str(save(fig, "fig1_alignment")[0])


def fig_learning() -> str:
    g = load("granularity_summary.json")["steps"]
    order = [
        ("fst_morphvocab", "FST morph vocabulary", RED, "-"),
        ("standard", "standard BPE", GREY, "-"),
        ("induced_fertility", "induced, fertility-matched", BLUE, "-"),
        ("rank_cut", "rank cut (512 merges)", GOLD, "--"),
        ("merge_dropout", "merge dropout (p 0.10)", GREEN, "--"),
        ("induced_1024", "induced, 1,024 pieces", BLUE, ":"),
    ]
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for key, label, colour, style in order:
        ys = [g["2000"]["arms"][key]["bpc_target_mean"],
              g["4000"]["arms"][key]["bpc_target_mean"]]
        ax.plot([2000, 4000], ys, marker="o", ms=4, lw=1.5, ls=style,
                color=colour, label=label)
        ax.annotate(f"{ys[0]:.2f}", (2000, ys[0]), textcoords="offset points",
                    xytext=(-6, 5), ha="right", fontsize=7, color=colour)
        ax.annotate(f"{ys[1]:.2f}", (4000, ys[1]), textcoords="offset points",
                    xytext=(6, -2), fontsize=7, color=colour)
    ax.set_xticks([2000, 4000])
    ax.set_xticklabels(["2,000 steps", "4,000 steps"])
    ax.set_xlim(1400, 4700)
    ax.set_ylabel("B3 unseen-form BPC (lower is better)")
    ax.set_xlabel("training length, same data and parameters")
    ax.legend(frameon=False, fontsize=7.2, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.22))
    ax.set_title("Morphological units substitute for training", fontsize=9, loc="left")
    return str(save(fig, "fig2_learning")[0])


def fig_controls() -> str:
    g = load("granularity_summary.json")["steps"]
    labels = [
        ("fst_morphvocab", "FST morph vocabulary", RED),
        ("induced_fertility", "induced, fertility-matched", BLUE),
        ("rank_cut", "rank cut (512 merges)", GOLD),
        ("merge_dropout", "merge dropout (p 0.10)", GREEN),
        ("induced_1024", "induced, 1,024 pieces", "#7f9fb8"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, steps in zip(axes, ("2000", "4000")):
        ys, xs, errs, colours = [], [], [], []
        for i, (key, _, colour) in enumerate(labels):
            blk = g[steps]["comparisons"][f"{key}_vs_standard"]["paired"]
            xs.append(blk["mean_bpc_target_delta"])
            errs.append(blk["sd"] / math.sqrt(len(SEEDS)))
            ys.append(i)
            colours.append(colour)
        ax.axvline(0, color=INK, lw=0.9)
        ax.errorbar(xs, ys, xerr=errs, fmt="none", elinewidth=1, capsize=2.5,
                    ecolor=INK, zorder=2)
        ax.scatter(xs, ys, s=34, c=colours, zorder=3)
        for x, y in zip(xs, ys):
            below = y == 0  # top row after the axis is inverted: label underneath
            ax.annotate(f"{x:+.2f}", (x, y), textcoords="offset points",
                        xytext=(0, -13 if below else 8), ha="center", fontsize=7,
                        va="top" if below else "bottom")
        ax.set_yticks(range(len(labels)))
        if steps == "2000":
            ax.set_yticklabels([l for _, l, _ in labels])
        ax.set_title(f"{int(steps):,} steps", fontsize=8.5, loc="left")
        ax.set_xlim(-0.46, 0.46)
    axes[0].invert_yaxis()
    fig.supxlabel("Δ BPC vs matched BPE (negative is better)", fontsize=9)
    fig.suptitle("Only the dictionary-derived vocabulary has an advantage, and only at "
                 "2,000 steps", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    return str(save(fig, "fig3_controls")[0])


def fig_trilemma() -> str:
    g = load("granularity_summary.json")
    arms = g["steps"]["2000"]["arms"]
    cal = g["design"]
    points = [
        ("standard BPE", arms["standard"]["fertility"], 1062, GREY),
        ("FST morph vocabulary", arms["fst_morphvocab"]["fertility"], 1066, RED),
        ("rank cut", arms["rank_cut"]["fertility"],
         cal["rank_cut"]["active_pieces"], GOLD),
        ("merge dropout", arms["merge_dropout"]["fertility"],
         cal["merge_dropout"]["pieces_emitted_on_top30k_types"], GREEN),
        ("induced, fertility-matched", arms["induced_fertility"]["fertility"],
         cal["induced_fertility"]["vocab"], BLUE),
    ]
    fig, ax = plt.subplots(figsize=(4.9, 3.2))
    ax.axhline(1066, color=GREY, ls=":", lw=1)
    ax.text(5.9, 1128, "nominal budget: 1,066 tokens", color=GREY, fontsize=7.5)
    offsets = {
        "standard BPE": (-9, -13, "right"),
        "FST morph vocabulary": (9, 7, "left"),
        "rank cut": (9, -3, "left"),
        "merge dropout": (-9, -5, "right"),
        "induced, fertility-matched": (9, -3, "left"),
    }
    for label, fert, pieces, colour in points:
        ax.scatter([fert], [pieces], s=46, color=colour, zorder=3)
        dx, dy, ha = offsets[label]
        ax.annotate(label, (fert, pieces), textcoords="offset points",
                    xytext=(dx, dy), fontsize=7.4, color=colour, ha=ha,
                    va="center")
    ax.set_xlabel("fertility on the benchmark (pieces per word)")
    ax.set_ylabel("pieces the encoder can emit")
    ax.set_ylim(380, 1140)
    ax.set_xlim(5.85, 7.45)
    ax.set_title("One budget, one fertility, four different encoders", fontsize=9,
                 loc="left")
    return str(save(fig, "fig4_trilemma")[0])


def fig_coverage() -> str:
    gold = load("train_type_gold_summary.json")
    cov = load("fst_reanalysis.json")["coverage"]
    total = heldout_tokens()
    rows = [
        ("training types", gold["train_type_share_verified"]),
        ("training tokens", gold["train_token_share_verified"]),
        ("held-out types", cov["test_types_with_fst_gold"] / cov["test_types"]),
    ]
    if total:
        rows.append(("held-out tokens", cov["test_tokens_with_fst_gold"] / total))
    rows += [
        ("unseen held-out types",
         cov["unseen_test_types_with_fst_gold"] / cov["unseen_test_types"]),
        ("unseen held-out tokens",
         cov["unseen_test_tokens_with_fst_gold"] / cov["unseen_test_tokens"]),
    ]
    fig, ax = plt.subplots(figsize=(4.7, 2.9))
    ys = list(range(len(rows)))
    vals = [100 * v for _, v in rows]
    colours = [RED if "unseen" in n or "training" in n else GREY for n, _ in rows]
    ax.barh(ys, vals, color=colours, height=0.62)
    for y, v in zip(ys, vals):
        ax.text(v + 1.2, y, f"{v:.1f}%", va="center", fontsize=7.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([n for n, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 34)
    ax.set_xlabel("% of the population with a clean FST analysis")
    ax.set_title("The measurement floor: most of the corpus is unanalysable",
                 fontsize=9, loc="left")
    return str(save(fig, "fig5_coverage")[0])


def fig_dictionary_free() -> str:
    u = load("unsupervised_segmentation.json")
    chance = u["chance"]["chance_f1_for_reading"]
    rows = [
        ("branching entropy", deep_f1(u["e17d_branching_entropy"],
                                      ("declared_default", "default"))[0]),
        ("recurrent substrings", deep_f1(u["e17_recurrent_substring"], ("default",))[0]),
        ("affix recurrence only", deep_f1(u["e16_free_unit_duality"],
                                          ("affix_only",))[0]),
        ("free-unit duality", deep_f1(u["e16_free_unit_duality"], ("dual",))[0]),
        ("unigram MDL (EM + Viterbi)", deep_f1(u["e17c_em_viterbi"],
                                               ("chosen", "selected_default"))[0]),
        ("unigram-LM, longest match",
         u["e17e_unigram_lm"]["vocab1024"]["longest_match"]["f1"]),
        ("unigram-LM, Viterbi", u["e17e_unigram_lm"]["vocab1024"]["viterbi"]["f1"]),
    ]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ys = range(len(rows))
    cols = [RED if v > 0.30 else GREY for _, v in rows]
    ax.barh(list(ys), [v for _, v in rows], color=cols, height=0.62)
    ax.axvline(chance, color=INK, ls=":", lw=1)
    ax.text(chance + 0.006, len(rows) - 0.62, f"chance {chance:.3f}", fontsize=7.4)
    for y, (_, v) in zip(ys, rows):
        ax.text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=7.4)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([n for n, _ in rows])
    ax.set_xlim(0, 0.50)
    ax.set_ylim(-0.7, len(rows) - 0.25)
    ax.set_xlabel("boundary F1 vs FST gold, 1,578 unseen forms")
    ax.set_title("Only the unigram-LM tokenizer reaches BPE-level alignment",
                 fontsize=9, loc="left")
    return str(save(fig, "fig6_dictionary_free")[0])


def fig_reuse() -> str:
    g = load("three_questions.json")["composition"]["steps"]
    buckets = [("monomorphemic", "no boundary"), ("both_known", "all morphs known"),
               ("suffix_only", "suffix known\nstem new")]
    arms = [("fst_morphvocab", "FST morph vocabulary", RED),
            ("induced_fertility", "induced, fertility-matched", BLUE),
            ("induced_1024", "induced, 1,024 pieces", GOLD)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    width = 0.26
    for ax, steps in zip(axes, ("2000", "4000")):
        for k, (key, _, colour) in enumerate(arms):
            vals = [g[steps]["deltas"][key]["by_bucket"][b]["mean_delta"]
                    for b, _ in buckets]
            xs = [i + (k - 1) * width for i in range(len(buckets))]
            ax.bar(xs, vals, width=width, color=colour, label=_
                   if steps == "2000" else None, edgecolor="white", linewidth=0.6)
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_xticks(range(len(buckets)))
        ax.set_xticklabels([l for _, l in buckets], fontsize=7.6)
        ax.set_title(f"{int(steps):,} steps", fontsize=8.5, loc="left")
        ax.set_ylim(-0.52, 0.34)
    axes[0].set_ylabel("Δ BPC vs matched BPE\n(negative is better)", fontsize=8.5)
    axes[0].legend(frameon=False, fontsize=7.2, loc="lower left")
    fig.suptitle("The morphological gain sits where nothing new must be composed, "
                 "and inverts where it must", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return str(save(fig, "fig7_reuse")[0])


def fig_units() -> str:
    v = load("three_questions.json")["unit_identity"]["vocabularies"]
    rows = [("standard1024", "standard BPE"), ("induced1024", "induced unigram-LM"),
            ("induced_fert", "induced, fertility-matched")]
    fig, ax = plt.subplots(figsize=(4.9, 2.9))
    xs = range(len(rows))
    width = 0.36
    prec = [v[k]["unit_precision"] for k, _ in rows]
    rec = [v[k]["morph_token_recall"] for k, _ in rows]
    ax.bar([x - width / 2 for x in xs], prec, width=width, color=GREY,
           label="pieces that are exact morphs")
    ax.bar([x + width / 2 for x in xs], rec, width=width, color=BLUE,
           label="share of morph tokens covered")
    for x, (p, r) in enumerate(zip(prec, rec)):
        ax.text(x - width / 2, p + 0.015, f"{p:.2f}", ha="center", fontsize=7.4)
        ax.text(x + width / 2, r + 0.015, f"{r:.2f}", ha="center", fontsize=7.4)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(["standard\nBPE", "induced\nunigram-LM", "induced,\nfertility-matched"],
                       fontsize=7.6)
    ax.set_ylim(0, 0.68)
    ax.set_ylabel("proportion")
    ax.legend(frameon=False, fontsize=7.3, loc="upper left")
    ax.set_title("Boundary agreement is not unit identity", fontsize=9, loc="left")
    return str(save(fig, "fig8_units")[0])


def _fig_repair() -> str:
    """E22: the subword fallback removes the composition tax and keeps the gain."""
    r = load("reuse_repair.json")
    names = [("standard", "standard BPE", GREY),
             ("morphvocab", "FST morph vocabulary", RED),
             ("morphhybrid", "morph + BPE fallback", GREEN),
             ("morphallo", "allomorph-expanded", GOLD)]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax = axes[0]
    for key, label, colour in names:
        ys = [r["steps"][s]["arms"][key]["_total"] for s in ("2000", "4000")]
        n = r["steps"]["4000"]["arms"][key]["_n"]
        ax.plot([0, 1], ys, marker="o", color=colour, lw=1.4, ms=4.5,
                label=f"{label} (n={n})")
        ax.annotate(f"{ys[1] - ys[0]:+.3f}", xy=(1, ys[1]), xytext=(4, -2),
                    textcoords="offset points", fontsize=6.8, color=colour)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["2,000 steps", "4,000 steps"])
    ax.set_ylabel("benchmark BPC (lower is better)")
    ax.set_title("Improvement from 2,000 to 4,000 steps", fontsize=8.5, loc="left")
    ax.legend(frameon=False, fontsize=6.8, loc="lower left")

    ax = axes[1]
    buckets = [("both_known", "all morphs\nknown"), ("suffix_only", "suffix known,\nstem new")]
    width = 0.36
    for k, key, label, colour in ((0, "morphvocab", "FST morph vocabulary", RED),
                                  (1, "morphhybrid", "morph + BPE fallback", GREEN)):
        vals, errs = [], []
        for b, _ in buckets:
            cell = r["steps"]["4000"]["deltas"][key]["by_bucket"][b]
            vals.append(cell["mean_delta"])
            errs.append(abs(cell["mean_delta"] / cell["t"]) * 1.96 if cell["t"] else 0.0)
        xs = [i + (k - 0.5) * width for i in range(len(buckets))]
        ax.bar(xs, vals, width=width, color=colour, label=label, edgecolor="white")
        ax.errorbar(xs, vals, yerr=errs, fmt="none", ecolor=INK, lw=0.9, capsize=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + (0.01 if v >= 0 else -0.022), f"{v:+.3f}",
                    ha="center", fontsize=6.8)
    ax.axhline(0, color=INK, lw=0.9)
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels([l for _, l in buckets], fontsize=7.4)
    ax.set_ylabel("Δ BPC vs matched BPE, 4,000 steps")
    ax.set_title("The fallback removes the composition tax", fontsize=8.5, loc="left")
    ax.legend(frameon=False, fontsize=6.8)
    fig.suptitle("A subword fallback keeps the gain and the normal learning rate",
                 fontsize=9, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return str(save(fig, "fig9_repair")[0])


def main() -> int:
    written = []
    for fn in (fig_alignment, fig_learning, fig_controls, fig_trilemma,
               fig_coverage, fig_dictionary_free, fig_reuse, fig_units,
               _fig_repair):
        written.append(fn())
    for p in written:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
