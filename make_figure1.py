"""Figure 1: different judges can return identical verdicts.

The verdict table is a toy example chosen by hand. The gold labels for each judge are
the verdicts with that judge's errors reversed, so all three judges return the same table
(Proposition 1a). Error rates and KR-20 are computed from the tables shown.

Usage: python make_figure1.py        writes figure1.svg and figure1.pdf
"""
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from estimators import kr20

mpl.rcParams.update({"font.family": "sans-serif", "svg.fonttype": "none", "pdf.fonttype": 42,
                     "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica",
                                         "DejaVu Sans"]})

INK, FILL, EDGE, RED = "#22313F", "#7C93A6", "#A9B4BE", "#D55E00"
RED_TEXT, ZONE, GREY = "#B34700", "#F4F6F8", "#555F69"

# rows are responses, columns are checklist elements
X = np.array([[1, 1, 1, 1, 1],
              [1, 1, 1, 1, 1],
              [1, 1, 1, 0, 1],
              [1, 0, 1, 0, 0],
              [0, 1, 0, 0, 0],
              [0, 0, 0, 0, 0]])
ERRORS = {"A": [],
          "B": [(0, 3), (3, 2), (4, 4)],
          "C": [(0, 0), (0, 2), (0, 3), (1, 1), (1, 2), (1, 4)]}
LABELS = {"A": "no errors", "B": "scattered errors", "C": "full marks for rows 1, 2"}


def gold(errors):
    g = X.copy()
    for i, j in errors:
        g[i, j] = 1 - g[i, j]
    return g


def draw():
    w, h, c = 5.5, 2.03, 0.122
    gw, gh, y0 = 5 * c, 6 * c, 0.655
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    mid = dict(ha="center", va="center")

    def cell(x, y, filled, fill, err=False, s=c):
        ax.add_patch(Rectangle((x, y), s, s, fc=fill if filled else "white", ec=EDGE, lw=0.6, zorder=2))
        if err:
            m = 0.012
            ax.add_patch(Rectangle((x + m, y + m), s - 2 * m, s - 2 * m, fc="none", ec=RED,
                                   lw=1.3, zorder=4, joinstyle="miter"))

    def grid(x, table, errors=(), fill=FILL):
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                cell(x + j * c, y0 + gh - (i + 1) * c, table[i, j], fill, (i, j) in errors)

    # left: what the responses contain, for three judges
    ax.add_patch(FancyBboxPatch((0.04, 0.04), 3.70, h - 0.08, fc=ZONE, ec=EDGE, lw=0.7, zorder=0,
                                boxstyle="round,pad=0,rounding_size=0.07"))
    ax.text(0.14, h - 0.17, "What the responses contain (gold labels)", ha="left", va="center",
            fontsize=8.5, fontweight="bold", color=INK)
    xs = {"A": 0.40, "B": 1.58, "C": 2.78}
    for k, x in xs.items():
        g = gold(ERRORS[k])
        rate = (g != X).mean()
        ax.text(x + gw / 2, h - 0.38, "scored by Judge " + k, fontsize=8, color=INK, **mid)
        ax.text(x + gw / 2, h - 0.52, LABELS[k], fontsize=7.5, color=GREY, **mid)
        grid(x, g, ERRORS[k])
        ax.text(x + gw / 2, y0 - 0.28, f"error rate {rate:.0%}", fontsize=7.5, fontweight="bold",
                color=RED_TEXT if rate else INK, **mid)
    ax.text(xs["A"] - 0.10, y0 + gh / 2, "responses", rotation=90, fontsize=7, color=GREY, **mid)
    ax.text(xs["A"] + gw / 2, y0 - 0.10, "elements", fontsize=7, color=GREY, **mid)
    for x, filled, err, text in [(0.40, 1, False, "element present"), (1.47, 0, False, "element absent"),
                                 (2.50, 0, True, "judge makes an error")]:
        cell(x, 0.105, filled, FILL, err, 0.10)
        ax.text(x + 0.16, 0.155, text, ha="left", va="center", fontsize=7, color=GREY)

    ax.add_patch(FancyArrowPatch((3.80, y0 + gh / 2), (4.28, y0 + gh / 2), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.1, color=INK, shrinkA=0, shrinkB=0))

    # right: what the evaluator sees
    xr = 4.44
    ax.text(xr + gw / 2, h - 0.17, "What the evaluator sees", fontsize=8.5, fontweight="bold", color=INK, **mid)
    ax.text(xr + gw / 2, h - 0.38, "verdicts", fontsize=8, color=INK, **mid)
    ax.text(xr + gw / 2, h - 0.52, "the same for A, B and C", fontsize=7.5, color=GREY, **mid)
    grid(xr, X, fill=INK)
    ax.text(xr + gw / 2, y0 - 0.28, f"KR-20 = {kr20(X.astype(float)):.2f}", fontsize=7.5,
            fontweight="bold", color=INK, **mid)
    return fig


if __name__ == "__main__":
    fig = draw()
    fig.savefig("figure1.svg")
    fig.savefig("figure1.pdf")
