"""Two figures for WSC draft v3.2 (PNG, 300 dpi, English labels).

  Report/wsc2027/figures/vic_signal.png   value of competitor information (VIC lagged, PPO reference) against the noise
                                          of the informed rival's demand signal, one line per smoothing weight, for
                                          the informed 100- and 150-room markets (advisor O1). Same numbers as
                                          Table 11. Source: HPC/results/sens/fixed_customer.csv.
  Report/wsc2027/figures/cycle_gate.png   the daily recommendation cycle with a gate that latches: once bookings leave
                                          the training band the night stays with the planner until arrival
                                          (Section 7.5, Appendix C). Replaces the TikZ drawing, whose loop sent every
                                          morning back through the check and whose box still said "Fair DLP".
Usage : python scripts/plot_wsc_v32_figs.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "Report" / "wsc2027" / "figures"
INK, MUTED, GRID = "#1a1a1a", "#8a8a84", "#e3e3dd"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "mathtext.fontset": "stix"})

NU = {0.05: "nu05", 0.15: "", 0.30: "nu30"}
TH = {0.1: "th01", 0.3: "", 0.6: "th06"}
LOOK = {0.1: ("#1baf7a", "^"), 0.3: ("#2a78d6", "o"), 0.6: ("#eb6834", "s")}


def preset(cap: str, nu: float, th: float) -> str:
    tag = NU[nu] + TH[th]
    if tag == "nu30":
        tag = "noisy"                                    # the single change nu = 0.30 keeps its first name
    return f"v2_{cap}_R1_kall" + (f"_{tag}" if tag else "")


def fig_signal() -> Path:
    s = pd.read_csv(REPO / "HPC" / "results" / "sens" / "fixed_customer.csv").set_index("preset")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.35), sharey=True)
    for ax, (cap, title) in zip(axes, (("medium", "100 rooms"), ("loose", "150 rooms"))):
        ax.axhline(3, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.axhline(0, color=INK, lw=0.6, zorder=1)
        for th, (c, m) in LOOK.items():
            r = s.loc[[preset(cap, nu, th) for nu in NU]]
            assert (r.seeds == 30).all() and (r.nights == 200).all(), r
            x = [nu + d for nu, d in zip(NU, [(th - 0.3) * 0.03] * 3)]      # small offset so the bars do not overlap
            ax.plot(x, r.vic * 100, color=c, lw=1.6, marker=m, ms=5, mec="white", mew=0.8, zorder=3,
                    label=rf"$\theta$ = {th}" + {0.1: " (heavier smoothing)", 0.3: " (base)",
                                                 0.6: " (lighter smoothing)"}[th])      # theta weighs today's reading
            ax.vlines(x, r.vic_lo * 100, r.vic_hi * 100, color=c, lw=1.2, zorder=2)
        ax.set_title(title, fontsize=8, loc="left", pad=3)
        ax.set_xticks(list(NU), ["0.05", "0.15 (base)", "0.30"])
        ax.set_xlim(0.02, 0.33)
        ax.set_xlabel(r"noise of the informed rival's signal, $\nu$")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=2.5)
    axes[0].set_ylabel("value of competitor\ninformation [%]")
    axes[0].set_ylim(-1, 9)
    axes[1].text(0.325, 2.85, "material (3%)", color=MUTED, fontsize=7, ha="right", va="top")
    axes[0].legend(title="smoothing weight", title_fontsize=7.5, fontsize=7.5, frameon=False, loc="upper right",
                   bbox_to_anchor=(1.0, 1.04), handlelength=1.8, labelspacing=0.25)
    fig.subplots_adjust(left=0.105, right=0.99, top=0.91, bottom=0.19, wspace=0.07)
    out = FIG / "vic_signal.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig_cycle() -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 2.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 31)
    ax.axis("off")
    box = dict(boxstyle="round,pad=0.25,rounding_size=0.7", fc="#efefec", ec=INK, lw=0.8)

    def node(x, y, w, h, text):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, **box))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.6, linespacing=1.15)
        return x, y, w, h

    def arrow(a, b, style="-", rad=0.0):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.0, color=INK, ls=style,
                                                        shrinkA=0, shrinkB=0, mutation_scale=8,
                                                        connectionstyle=f"arc3,rad={rad}"))

    pms = node(11.5, 23.5, 21, 7, "PMS: bookings on hand,\nrooms left, yesterday's\nown price")
    rs = node(11.5, 14, 21, 5.4, "Rate shopper: yesterday's\ncompetitor rates")
    gx, gy, gw, gh = 39, 19, 27, 12
    ax.add_patch(Polygon([(gx - gw / 2, gy), (gx, gy + gh / 2), (gx + gw / 2, gy), (gx, gy - gh / 2)],
                         fc="#fbf6cf", ec=INK, lw=0.8))
    ax.text(gx, gy, "Bookings on hand\ninside the agent's 1–99%\nband for this day?", ha="center", va="center", fontsize=7.4,
            linespacing=1.1)
    agent = node(61, 25.5, 19, 5.2, "Agent:\nrecommended price")
    dlp = node(61, 12, 19, 7, "Equally informed DLP:\nplanner's price, on every\nlater day until arrival")
    limit = node(81, 19, 14.5, 7, "Daily change\nlimit (set by\nthe manager)")
    pub = node(94.5, 19, 9, 5.2, "Published\nprice")

    arrow((22, 23.5), (27.5, 20.4))
    arrow((22, 14), (27.5, 17.6))
    ax.plot([gx, gx], [gy + gh / 2, 25.5], color=INK, lw=1.0)
    arrow((gx, 25.5), (51.5, 25.5))
    ax.text(gx + 1, 26.3, "yes", fontsize=7.4, ha="left", va="bottom")
    ax.plot([gx, gx], [gy - gh / 2, 12], color=INK, lw=1.0)
    arrow((gx, 12), (51.5, 12))
    ax.text(gx + 1, 11.2, "no", fontsize=7.4, ha="left", va="top")
    arrow((70.5, 25.5), (73.75, 21.2))
    arrow((70.5, 12), (73.75, 16.8))
    arrow((88.25, 19), (90, 19))
    # yes-branch: back through the check next morning
    ax.plot([94.5, 94.5, 11.5], [16.4, 2.2, 2.2], color=INK, lw=1.0, ls=(0, (4, 3)))
    arrow((11.5, 2.2), (11.5, 11.3), style=(0, (4, 3)))
    ax.text(13.5, 2.9, "next morning, while the night is with the agent: new bookings and rival rates", fontsize=7.2,
            ha="left", va="bottom")
    # no-branch: the night stays with the planner
    ax.plot([66, 66, 56, 56], [8.5, 6.0, 6.0, 8.5], color=INK, lw=1.0, ls=(0, (4, 3)))
    arrow((56, 6.2), (56, 8.5), style=(0, (4, 3)))
    ax.text(67, 6.3, "next morning: new bookings and\nrival rates, no further check", fontsize=7.2, ha="left",
            va="center", linespacing=1.1)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    out = FIG / "cycle_gate.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(fig_signal(), fig_cycle())
