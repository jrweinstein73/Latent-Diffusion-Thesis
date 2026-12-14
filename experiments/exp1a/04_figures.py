"""04 - Figures (PDF) and LaTeX table from the 03 CSVs.

  fig1_per_homograph.pdf   balanced accuracy per homograph, 4 bars per word, chance line
  fig2_slot_heatmap.pdf    homograph x slot (1-16) balanced accuracy
  fig3_pair_loho.pdf       pair-probe balanced accuracy per held-out homograph
  table_1a_summary.tex     per representation: mean bacc, selectivity, ablation gap,
                           averaged over words, with 95% bootstrap CIs (resampling words)

Colours: two dark / two light fills plus hatching and black edges, so the four bar
types remain distinct for colour-blind readers and in grayscale print. The heatmap uses
cividis (perceptually uniform, monotone in lightness).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_config, results_path

STYLE = {  # representation -> (label, fill, hatch)
    "cosmos_full": ("COSMOS full (PCA 256)", "#1D4F91", ""),
    "cosmos_ablated": ("COSMOS ablated (PCA 256)", "#9CC3EA", "///"),
    "bert_token": ("BERT homograph token", "#D06A12", "\\\\\\"),
    "bert_mean": ("BERT mean-pooled", "#F7D2A6", "..."),
    "bert_mean_ablated": ("BERT mean-pooled ablated", "#D9D9D9", "xx"),
}
FIG_REPS = ["cosmos_full", "cosmos_ablated", "bert_token", "bert_mean"]
TABLE_LABELS = {"cosmos_full": "COSMOS full (PCA-256)", "cosmos_ablated": "COSMOS ablated (PCA-256)",
                "bert_token": "BERT token", "bert_mean": "BERT mean-pooled",
                "bert_mean_ablated": "BERT mean-pooled, ablated"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "hatch.linewidth": 0.6, "axes.axisbelow": True})


def bootstrap_ci(x, n_boot, ci, seed):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    a = (1 - ci) / 2
    return float(x.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def grouped_hbars(ax, df, value, err, order, reps):
    """Horizontal grouped bars (one group per word, top = first in `order`)."""
    n = len(reps)
    h = 0.8 / n
    ypos = np.arange(len(order))[::-1]
    for k, r in enumerate(reps):
        sub = df[df.representation == r].set_index("word" if "word" in df else "held_out_word").reindex(order)
        label, color, hatch = STYLE[r]
        ax.barh(ypos + (n / 2 - k - 0.5) * h, sub[value], height=h * 0.92, color=color, hatch=hatch,
                edgecolor="black", linewidth=0.4, label=label,
                xerr=sub[err] if err and err in sub else None,
                error_kw={"elinewidth": 0.5, "capsize": 0, "ecolor": "0.25"})
    ax.set_yticks(ypos)
    ax.set_yticklabels(order)
    ax.axvline(0.5, color="black", ls="--", lw=0.8)
    ax.text(0.5, 0.0, " chance", transform=ax.get_xaxis_transform(), va="bottom", ha="left", fontsize=7,
            color="0.2")
    ax.grid(axis="x", color="0.88", lw=0.5)


def fig1(cfg, per):
    reps = [r for r in FIG_REPS if r in set(per.representation)]
    order = (per[per.representation == reps[0]].sort_values("bacc_mean", ascending=False).word.tolist())
    fig, ax = plt.subplots(figsize=(6.3, 0.34 * len(order) + 1.3))
    grouped_hbars(ax, per, "bacc_mean", "bacc_sd", order, reps)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("Balanced accuracy (mean ± SD over article-grouped folds)")
    ax.set_title(f"Sense probe per homograph (sorted by {STYLE[reps[0]][0]})", fontsize=9, loc="left")
    ax.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(results_path(cfg, "fig1_per_homograph.pdf"))
    plt.close(fig)
    return order


def fig2(cfg, slots, order):
    piv = slots.pivot(index="word", columns="slot", values="bacc_mean").reindex(order)
    fig, ax = plt.subplots(figsize=(6.3, 0.26 * len(order) + 1.4))
    im = ax.imshow(piv.values, cmap="cividis", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel("Latent slot")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Balanced accuracy (0.5 = chance)")
    ax.set_title("Sense probe on each 768-d slot alone", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(results_path(cfg, "fig2_slot_heatmap.pdf"))
    plt.close(fig)


def fig3(cfg, loho):
    reps = [r for r in FIG_REPS if r in set(loho.representation)]
    order = loho[loho.representation == reps[0]].sort_values("bacc", ascending=False).held_out_word.tolist()
    pair_only = set(loho.loc[loho.word_group == "pair-only", "held_out_word"])
    fig, ax = plt.subplots(figsize=(6.3, 0.34 * len(order) + 1.3))
    grouped_hbars(ax, loho, "bacc", None, order, reps)
    ax.set_yticklabels([f"{w} †" if w in pair_only else w for w in order])
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("Balanced accuracy on held-out homograph (same vs. different sense)")
    ax.set_title("Pair probe, leave one homograph out" + ("   († = pair-only word)" if pair_only else ""),
                 fontsize=9, loc="left")
    ax.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(results_path(cfg, "fig3_pair_loho.pdf"))
    plt.close(fig)


def latex_table(cfg, per, gap):
    fc = cfg["figures"]
    B, ci, seed = int(fc["bootstrap_resamples"]), float(fc["ci"]), int(cfg["seed"])
    gap_col = {"cosmos_full": "gap_cosmos", "bert_mean": "gap_bert_mean"}

    def fmt(m, lo, hi):
        return "---" if not np.isfinite(m) else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

    rows, summary = [], []
    for r in [x for x in TABLE_LABELS if x in set(per.representation)]:
        sub = per[per.representation == r]
        b = bootstrap_ci(sub.bacc_mean, B, ci, seed)
        s = bootstrap_ci(sub.selectivity, B, ci, seed) if "selectivity" in sub else (np.nan,) * 3
        g = bootstrap_ci(gap[gap_col[r]], B, ci, seed) if r in gap_col and gap_col[r] in gap else (np.nan,) * 3
        rows.append(f"{TABLE_LABELS[r]} & {fmt(*b)} & {fmt(*s)} & {fmt(*g)} \\\\")
        summary.append({"representation": r, "bacc": b[0], "bacc_lo": b[1], "bacc_hi": b[2],
                        "selectivity": s[0], "sel_lo": s[1], "sel_hi": s[2],
                        "ablation_gap": g[0], "gap_lo": g[1], "gap_hi": g[2], "n_words": int(sub.word.nunique())})
    n_words = per.word.nunique()
    pct = int(round(ci * 100))
    tex = "\n".join([
        "% Generated by experiments/exp1a/04_figures.py -- requires \\usepackage{booktabs}",
        "\\begin{table}[t]", "\\centering", "\\small",
        "\\begin{tabular}{lccc}", "\\toprule",
        f"Representation & Balanced acc. & Selectivity & Ablation gap \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular}",
        f"\\caption{{Linear sense probes, averaged over {n_words} homographs "
        f"(mean [{pct}\\% bootstrap CI over words, {B:,} resamples]). Balanced accuracy: chance $=0.5$; "
        "article-grouped nested CV. Selectivity: real minus control-task balanced accuracy "
        "(random label per article). Ablation gap: full minus [MASK]-ablated balanced accuracy, "
        "for the matching full representation.}",
        "\\label{tab:exp1a-summary}", "\\end{table}", ""])
    with open(results_path(cfg, "table_1a_summary.tex"), "w") as f:
        f.write(tex)
    pd.DataFrame(summary).to_csv(results_path(cfg, "1a_summary_bootstrap.csv"), index=False)
    return pd.DataFrame(summary)


def main():
    cfg = load_config()
    per = pd.read_csv(results_path(cfg, "1a_per_homograph.csv"))
    gap = pd.read_csv(results_path(cfg, "1a_ablation_gap.csv"))
    order = fig1(cfg, per)
    print("saved fig1_per_homograph.pdf")
    if results_path(cfg, "1a_slots.csv").exists():
        fig2(cfg, pd.read_csv(results_path(cfg, "1a_slots.csv")), order)
        print("saved fig2_slot_heatmap.pdf")
    fig3(cfg, pd.read_csv(results_path(cfg, "1a_pair_loho.csv")))
    print("saved fig3_pair_loho.pdf")
    summ = latex_table(cfg, per, gap)
    print("saved table_1a_summary.tex\n")
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
