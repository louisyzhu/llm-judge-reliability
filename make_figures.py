"""Data figures of "Three Ways Classical Test Theory Can Mislead About LLM Judges".

Usage:  python make_figures.py     # writes figure2.pdf figure3.pdf figureA1.pdf
Requires judge_item_bank.csv, sweep_grid.json, estimators.py and sweeps.py alongside.
Figure 1 has its own script, make_figure1.py. Output is vector PDF with embedded fonts.
"""
import json

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from estimators import phi_lambda
from sweeps import ll_estimand_control

K = 10
INK, FILL, EDGE, RED, GREY = "#22313F", "#7C93A6", "#A9B4BE", "#D55E00", "#555F69"
RED_TEXT, GRID = "#B34700", "#E8EBEE"
BLUES = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#B9C6D1", "#5B7488", INK])

mpl.rcParams.update({
    "pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.it": "sans:italic", "mathtext.rm": "sans",
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.7, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "legend.frameon": False,
})


def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", pad=6)


def load_bank(path="judge_item_bank.csv"):
    df = pd.read_csv(path)
    g = [f"gold_e{i+1}" for i in range(K)]
    j = [f"judge_e{i+1}" for i in range(K)]
    sc = df.dropna(subset=j)
    return sc[g].to_numpy(float), sc[j].to_numpy(float)


def load_grid(path="sweep_grid.json"):
    d = json.load(open(path))
    return (np.array(d["kr20_mean"]), np.array(d["kr20_sd"]),
            d["rows_bank_spread"], d["cols_judge_error"],
            np.array(d["measured_error_run"]["kr20_mean"]),
            np.array(d["measured_error_run"]["kr20_sd"]))


def figure2(path=None):
    """KR-20 against the spread of the responses and the error rate of the judge."""
    M, SD, rows, cols, m472, s472 = load_grid()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.5, 1.88), layout="constrained",
                                  gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    a.pcolormesh(np.arange(len(cols) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5, M, cmap=BLUES,
                 vmin=-0.05, vmax=0.85, linewidth=0.5, edgecolors="white")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = 0.0 if abs(M[i, j]) < 0.005 else M[i, j]
            a.text(j, i, f"{v:.2f}".replace("-", "\N{MINUS SIGN}"), ha="center", va="center",
                   fontsize=7, color="white" if M[i, j] > 0.38 else INK)
    for x, y in ((1.5, 2.5), (2.5, 3.5)):
        a.add_patch(Rectangle((x + 0.03, y + 0.03), 0.94, 0.94, fill=False, ec=RED, lw=1.6, zorder=5))
    a.set_xticks(range(5), [f"{v:.0%}" for v in cols])
    a.set_yticks(range(5), [f"{v:.1f}" for v in rows])
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xlabel("error rate of the judge")
    a.set_ylabel("spread of the responses")
    title(a, "a", "mean KR-20")

    b.fill_between(rows, m472 - s472, m472 + s472, color=INK, alpha=0.15, lw=0)
    b.plot(rows, m472, "-o", color=INK, lw=1.4, ms=3.6)
    b.set_xticks(rows, [f"{v:.1f}" for v in rows])
    b.set_xlabel("spread of the responses")
    title(b, "b", "error rate fixed at 4.72%")
    x = [v * 100 for v in cols]
    c.fill_between(x, M[-1] - SD[-1], M[-1] + SD[-1], color=RED, alpha=0.15, lw=0)
    c.plot(x, M[-1], "-s", color=RED, lw=1.4, ms=3.6)
    c.set_xticks([0, 10, 20, 30], ["0%", "10%", "20%", "30%"])
    c.set_xlabel("error rate of the judge")
    title(c, "c", "spread fixed at 0.8")
    for ax in (b, c):
        ax.set_ylim(-0.12, 0.85)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_ylabel("KR-20")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    if path:
        fig.savefig(path)
    return fig


def figure3(path=None):
    """Phi(lambda) against accuracy, and accuracy against two different criteria."""
    cuts = np.array([4, 5, 6, 7])
    G, J = load_bank()
    gt, jt = G.sum(1), J.sum(1)
    ca = np.array([float(np.mean((jt >= c) == (gt >= c))) for c in cuts])
    phi = np.array([phi_lambda(J, c) for c in cuts])
    ctrl = ll_estimand_control()
    own = np.array([ctrl[c]["vs_own_true"] for c in cuts])
    gold = np.array([ctrl[c]["vs_gold"] for c in cuts])
    fig, (p, q) = plt.subplots(1, 2, figsize=(5.5, 1.95), layout="constrained")
    gold_style = dict(marker="o", ls="", color=INK, ms=5, zorder=3, label="accuracy against gold labels")
    other = dict(marker="s", ls="", color="white", mec=RED, mew=1.4, ms=4.8, zorder=3)
    for ax, y, z, fmt, name in ((p, ca, phi, "{:.2f}", r"$\Phi(\lambda)$"),
                                (q, gold, own, "{:.3f}", "accuracy against the judge's own true score")):
        ax.vlines(cuts, y, z, color=EDGE, lw=1.2, zorder=1)
        ax.plot(cuts, y, **gold_style)
        ax.plot(cuts, z, label=name, **other)
        for x, u, v in zip(cuts, y, z):
            ax.text(x + 0.09, (u + v) / 2, fmt.format(abs(u - v)), ha="left", va="center", fontsize=7, color=GREY)
        ax.set_xticks(cuts)
        ax.set_xlim(3.6, 7.6)
        ax.set_xlabel("pass mark (elements)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    p.set_ylim(0, 1.05)
    p.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    p.set_ylabel("value")
    q.set_ylim(0.7, 1.03)
    q.set_yticks([0.7, 0.8, 0.9, 1.0])
    q.set_ylabel("accuracy")
    p.legend(loc="lower left", handletextpad=0.2, borderpad=0.2)
    q.legend(loc="upper right", handletextpad=0.2, borderpad=0.0)
    title(p, "a", "our bank")
    title(q, "b", "simulation without element sampling")
    if path:
        fig.savefig(path)
    return fig


def figureA1(path=None):
    """Score distributions, error rate by checklist position, and judge against gold totals."""
    G, J = load_bank()
    gt, jt = G.sum(1), J.sum(1)
    pe = (J != G).mean(axis=0)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.5, 1.95), layout="constrained")
    bins = np.arange(-0.5, K + 1.5, 1)
    a.hist(gt, bins=bins, color="#C3CDD6", label="gold labels", zorder=2)
    a.hist(jt, bins=bins, histtype="step", lw=1.4, color=RED, label="LLM judge", zorder=3)
    a.set_xticks([0, 2, 4, 6, 8, 10])
    a.set_xlabel("total score")
    a.set_ylabel("number of responses")
    a.set_ylim(0, 47)
    a.legend(loc="upper left", handlelength=1.0, borderpad=0, bbox_to_anchor=(0.0, 1.02))
    title(a, "a", "total scores")
    b.bar(np.arange(1, K + 1), pe, color=FILL, width=0.75, zorder=2)
    b.axhline(pe.mean(), color=RED, ls="--", lw=1.0, zorder=3)
    b.text(K + 0.5, pe.mean() + 0.005, f"overall {pe.mean():.2%}", color=RED_TEXT, fontsize=7,
           va="bottom", ha="right")
    b.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    b.set_yticks([0, 0.05, 0.10, 0.15], ["0%", "5%", "10%", "15%"])
    b.set_ylim(0, 0.16)
    b.set_xlabel("checklist position")
    b.set_ylabel("error rate of the judge")
    title(b, "b", "errors by position")
    rg = np.random.default_rng(7)
    c.plot([0, K], [0, K], "--", color=GREY, lw=0.9, zorder=1)
    c.scatter(gt + rg.uniform(-0.16, 0.16, len(gt)), jt + rg.uniform(-0.16, 0.16, len(jt)), s=8,
              alpha=0.40, color=INK, edgecolors="none", zorder=2)
    c.set_xlim(-0.6, K + 0.6)
    c.set_ylim(-0.6, K + 0.6)
    c.set_xticks([0, 2, 4, 6, 8, 10])
    c.set_yticks([0, 2, 4, 6, 8, 10])
    c.set_xlabel("gold total")
    c.set_ylabel("total from the judge")
    title(c, "c", "judge against gold")
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    if path:
        fig.savefig(path)
    return fig


if __name__ == "__main__":
    figure2("figure2.pdf")
    figure3("figure3.pdf")
    figureA1("figureA1.pdf")
    print("wrote figure2.pdf figure3.pdf figureA1.pdf")
