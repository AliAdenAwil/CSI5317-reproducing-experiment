"""Rebuild Figure 4 of Marchesin & Silvello (SIGMOD 2025) from result TSVs.

Layout follows the paper: one row per sampling strategy (SRS, TWCS), one panel
per dataset, and within each panel one Wilson/aHPD bar pair per confidence
level 1 - alpha. Bars are mean annotation cost in hours over the repetitions,
error bars are one standard deviation, and the label above each pair is the
cost reduction of aHPD relative to Wilson.

Usage:
    .venv/bin/python repro/plot_fig4.py                       # authors' code results
    .venv/bin/python repro/plot_fig4.py --results DIR --out NAME --title "..."

DIR must contain alpha=<a>/<DATASET>_<SAMPLING>_<wilson|bayesHPD>.tsv files
with an annotCost column. Cells whose files are missing are left blank.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent

DATASETS = [  # (file tag, panel label, ground-truth accuracy from Table 1)
    ("YAGO", "YAGO", 0.99),
    ("NELL", "NELL", 0.91),
    ("DBPEDIA", "DBPEDIA", 0.85),
    ("FACTBENCH-MQ", "FACTBENCH", 0.54),
]
ALPHAS = ["0.10", "0.05", "0.01"]
SAMPLINGS = [("SRS", "(a) Simple random sampling (SRS)"),
             ("TWCS", "(b) Two-stage weighted cluster sampling (TWCS, m = 3)")]
SERIES = [  # (file tag, legend label, fill, hatch)
    ("wilson", "Wilson", "#2a78d6", None),
    ("bayesHPD", "aHPD", "#eb6834", "////"),
]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
BAR_W = 0.36


def load(results, alpha, dataset, sampling, ci):
    path = results / f"alpha={alpha}" / f"{dataset}_{sampling}_{ci}.tsv"
    if not path.exists():
        return None
    cost = pd.read_csv(path, sep="\t")["annotCost"]
    return cost.mean(), cost.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=HERE / "results_authors")
    ap.add_argument("--out", default="fig4_authors_code")
    ap.add_argument("--title", default="Figure 4 reproduced with the authors' code")
    args = ap.parse_args()

    plt.rcParams.update({
        "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "hatch.linewidth": 0.8, "hatch.color": SURFACE,
    })
    fig = plt.figure(figsize=(13, 7.4), facecolor=SURFACE)
    rows = fig.subfigures(2, 1, hspace=0.06)
    missing = 0

    for sub, (sampling, row_title) in zip(rows, SAMPLINGS):
        sub.set_facecolor(SURFACE)
        sub.suptitle(row_title, x=0.012, ha="left", fontsize=12.5, fontweight="bold")
        axes = sub.subplots(1, 4)
        sub.subplots_adjust(left=0.06, right=0.995, top=0.84, bottom=0.2, wspace=0.24)

        for ax, (ds, label, mu) in zip(axes, DATASETS):
            top = 0.0
            for i, alpha in enumerate(ALPHAS):
                cells = {}
                for j, (ci, _, color, hatch) in enumerate(SERIES):
                    stat = load(args.results, alpha, ds, sampling, ci)
                    if stat is None:
                        missing += 1
                        continue
                    cells[ci] = stat
                    mean, sd = stat
                    ax.bar(i + (j - 0.5) * (BAR_W + 0.03), mean, BAR_W, color=color,
                           hatch=hatch, edgecolor=SURFACE, linewidth=0, zorder=2)
                    ax.errorbar(i + (j - 0.5) * (BAR_W + 0.03), mean, yerr=sd, color=INK,
                                elinewidth=1.1, capsize=3, capthick=1.1, zorder=3)
                    top = max(top, mean + sd)
                if len(cells) == 2:
                    w, h = cells["wilson"], cells["bayesHPD"]
                    red = 100 * (h[0] / w[0] - 1)
                    text = f"{red:+.0f}%".replace("-", "−") if round(red) != 0 else "0%"
                    ax.annotate(text, (i, max(w[0] + w[1], h[0] + h[1])), xytext=(0, 5),
                                textcoords="offset points", ha="center", va="bottom",
                                fontsize=10.5, fontweight="bold", color=INK)
            ax.set_ylim(0, top * 1.2 if top else 1)
            ax.set_xlim(-0.6, len(ALPHAS) - 0.4)
            ax.set_xticks(range(len(ALPHAS)), [f"{1 - float(a):.2f}" for a in ALPHAS])
            ax.set_xlabel(f"{label} (μ = {mu:.2f})\nconfidence level 1 − α")
            ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=0)
        axes[0].set_ylabel("Annotation cost (hours)")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor=SURFACE, linewidth=0)
               for _, _, c, h in SERIES]
    fig.legend(handles, [s[1] for s in SERIES], loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.995, 1.065), fontsize=11.5, handlelength=1.6)
    fig.suptitle(args.title, x=0.012, ha="left", y=1.05, fontsize=13.5)
    fig.text(0.012, -0.012,
             "Bars: mean over 1,000 repetitions; error bars: ±1 standard deviation; "
             "labels: cost change of aHPD relative to Wilson.",
             fontsize=10, color=MUTED, ha="left", va="top")

    outdir = HERE / "figures"
    outdir.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{args.out}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {outdir / args.out}.png and .pdf ({missing} of 48 result files missing)")


if __name__ == "__main__":
    main()
