"""Two figures for WSC draft v4.0 (PNG, 300 dpi, English labels, the serif face of the other figures).

  Report/wsc2027/figures/pipeline_v4.png   Figure 1, the training and evaluation pipeline, redrawn in matplotlib (no
                                           LaTeX on this machine) with the paper's terms: "equally informed planners"
                                           and "clairvoyant reference" (the TikZ drawing still said "fair planners"
                                           and "oracle").
  Report/wsc2027/figures/vic_markets.png   new Figure 2, the value of competitor information in the six markets under
                                           three measurements: PPO reference, tuned PPO (each regime with its own
                                           tuned settings) and each market's best informed online learner against its
                                           best blind one. Values and intervals are those printed in Table 5 (rows 1,
                                           3 and 10); the point estimates are asserted against
                                           HPC/results/algos/vic_learners_fc.csv.
Usage : python scripts/plot_wsc_v4_figs.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "Report" / "wsc2027" / "figures"
INK, INK2, MUTED, GRID = "#1a1a1a", "#52514e", "#8a8a84", "#e3e3dd"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "mathtext.fontset": "stix"})

CELLS = ["v2_tight_R1_kall", "v2_medium_R1_kall", "v2_loose_R1_kall",
         "v2_tight_R0_kall", "v2_medium_R0_kall", "v2_loose_R0_kall"]
LABELS = ["60 rooms, informed", "100 rooms, informed", "150 rooms, informed",
          "60 rooms, uninformed", "100 rooms, uninformed", "150 rooms, uninformed"]
# (value, low, high) in %, as printed in Table 5 of the draft
TABLE5 = {
    "PPO": [(0.6, 0.1, 1.2), (2.5, 1.8, 3.3), (6.0, 5.0, 7.1), (0.1, -0.4, 0.5), (0.5, -0.1, 1.1), (0.5, -0.4, 1.4)],
    "PPO tuned (both)": [(1.2, 0.2, 2.9), (1.9, 1.3, 2.5), (4.4, 3.5, 5.3), (0.9, 0.5, 1.4), (2.5, 1.6, 3.5),
                         (3.0, 2.2, 3.9)],
    "best of all (envelope)": [(0.8, 0.2, 1.2), (2.6, 1.9, 3.3), (4.4, 3.5, 5.3), (0.3, 0.1, 0.6), (0.9, 0.4, 1.4),
                               (1.9, 1.3, 2.5)],
}
LOOK = {"PPO": ("PPO reference", "#2a78d6", "o", 6.0, +0.24),
        "PPO tuned (both)": ("tuned PPO, each regime with its own settings", "#1baf7a", "^", 6.0, 0.0),
        # "lagged", not "informed": informed is the rival template of the row labels (review of v4.0)
        "best of all (envelope)": ("best lagged learner against best blind learner", INK, "D", 4.6, -0.24)}


def fig_vic_markets() -> Path:
    v = pd.read_csv(REPO / "HPC" / "results" / "algos" / "vic_learners_fc.csv").set_index(["learner", "preset"])
    for key, rows in TABLE5.items():
        for c, (val, lo, hi) in zip(CELLS, rows):
            r = v.loc[(key, c)]
            assert abs(100 * r.vic - val) < 0.051, (key, c, r.vic, val)          # same point estimate as the table
            assert abs(100 * r.lo - lo) < 0.16 and abs(100 * r.hi - hi) < 0.16, (key, c, r.lo, r.hi, lo, hi)
    y = [6.4, 5.4, 4.4, 2.8, 1.8, 0.8]                                           # informed block, then uninformed
    fig, ax = plt.subplots(figsize=(6.5, 2.75))
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    ax.axvline(3, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(3.06, 7.02, "material (3%)", color=MUTED, fontsize=7, ha="left", va="center")
    for key, (label, colour, marker, ms, dy) in LOOK.items():
        yy = [a + dy for a in y]
        vals = TABLE5[key]
        ax.hlines(yy, [lo for _, lo, _ in vals], [hi for _, _, hi in vals], color=colour, lw=1.5, zorder=2)
        ax.plot([val for val, _, _ in vals], yy, ls="none", marker=marker, ms=ms, color=colour, mec="white", mew=0.7,
                label=label, zorder=3)
    for a in y:
        ax.axhline(a - 0.5, color=GRID, lw=0.5, zorder=0)
    ax.set_yticks(y, LABELS)
    ax.set_ylim(0.2, 7.3)
    ax.set_xlim(-1, 8)
    ax.set_xticks(range(-1, 9))
    ax.set_xlabel("value of competitor information [% of profit]")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.36, -0.20), ncol=3, frameon=False, fontsize=7.6,
              handletextpad=0.3, columnspacing=1.4)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.985, bottom=0.30)
    out = FIG / "vic_markets.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig_pipeline() -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 1.32))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20.5)
    ax.axis("off")
    grey = dict(boxstyle="round,pad=0.2,rounding_size=0.6", fc="#f0f0ee", ec=INK, lw=0.7)
    pale = dict(boxstyle="round,pad=0.2,rounding_size=0.6", fc="#fbf6cf", ec=INK, lw=0.7)

    def node(x, w, text, y=14.5, h=10.0, style=grey):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, **style))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.2, linespacing=1.12)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK, shrinkA=0, shrinkB=0,
                                                        mutation_scale=7))

    w, gap = 14.3, 2.5
    xs = [w / 2 + 0.7 + k * (w + gap) for k in range(6)]
    texts = ["Market simulator\n(Sections 3 and 5):\nsix markets", "Training: PPO and\nalternatives, 30\nseeds of 1.2 M steps",
             "Checkpoint with\nthe highest\ntraining return", "Evaluation on\n200 test nights,\nstandard and\nfixed-customer mode",
             "Two-level\nbootstrap over\nseeds and nights", "Comparison\nwith the\nbenchmarks"]
    for x, t in zip(xs, texts):
        node(x, w, t)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow((a + w / 2 + 0.25, 14.5), (b - w / 2 - 0.25, 14.5))
    bx, bw, by, bh = 57.0, 55.0, 3.6, 5.6
    node(bx, bw, "Benchmarks in the same simulator: practice rules, equally informed\nplanners (myopic, DLP, SAA) and "
                 "the clairvoyant reference", y=by, h=bh, style=pale)
    ax.plot([xs[0], xs[0]], [14.5 - 5.2, by], color=INK, lw=0.9)                 # simulator down, then to the benchmarks
    arrow((xs[0], by), (bx - bw / 2 - 0.25, by))
    ax.plot([bx + bw / 2 + 0.25, xs[5]], [by, by], color=INK, lw=0.9)            # benchmarks across, then up
    arrow((xs[5], by), (xs[5], 14.5 - 5.25))
    fig.subplots_adjust(left=0.004, right=0.996, top=0.99, bottom=0.01)
    out = FIG / "pipeline_v4.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(fig_vic_markets(), fig_pipeline())
