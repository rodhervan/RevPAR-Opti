"""Learning curves of a 30-seed configuration (style of a training-curve slide):
thin line per seed, thick mean, the best fixed price as a dashed reference, and the
last 30 iterations shaded with the gain over that window.

Inputs : checkpoints_hpc30/<preset>_<regime>[_s<seed>]/progress.csv (LIGHT fetch is enough)
         HPC/results/hpc30/bracket/<preset>.csv (best fixed price, evaluated)
Output : Report/advisor_report/figures/curvas_<preset>_<regime>.png
Usage  : python scripts/plot_learning_curves.py v2_medium_R1_kall lagged
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, AQUA, YELLOW = "#256abf", "#1baf7a", "#eda100"
STEPS_PER_ITER = 8000


def main(preset: str, regime: str) -> Path:
    root = REPO / "checkpoints_hpc30"
    runs = sorted([root / f"{preset}_{regime}"] + list(root.glob(f"{preset}_{regime}_s*")))
    curves = {}
    for d in runs:
        f = d / "progress.csv"
        if f.exists():
            p = pd.read_csv(f).drop_duplicates("iter", keep="last").set_index("iter")["return_usd"]
            curves[d.name] = p
    M = pd.DataFrame(curves).sort_index()
    x = M.index.to_numpy() * STEPS_PER_ITER / 1000
    mean = M.mean(axis=1).to_numpy()
    br = pd.read_csv(REPO / "HPC" / "results" / "hpc30" / "bracket" / f"{preset}.csv")
    fixed = br[br["policy"].str.startswith("Fixed best")]
    fixed_v, fixed_name = fixed["profit"].mean(), fixed["policy"].iloc[0]

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    lo_win = x[-30] if len(x) >= 30 else x[0]
    ax.axvspan(lo_win, x[-1], color="#fdf1d8", zorder=0)
    for c in M.columns:
        ax.plot(x, M[c].to_numpy(), color=BASE, lw=0.7, alpha=0.8, zorder=1)
    ax.plot(x, mean, color=BLUE, lw=2.6, zorder=3)
    ax.text(x[-1] + 15, mean[-1], f"media de\nlas {M.shape[1]}", color=BLUE, fontsize=10, va="center", fontweight="bold")
    ax.axhline(fixed_v, color=AQUA, lw=1.4, ls=(0, (5, 3)), zorder=2)
    ax.text(x[0] + 10, fixed_v - 250, f"mejor precio fijo ({fixed_name.split('(')[1].rstrip(')')}): {fixed_v:,.0f} USD".replace(",", " "),
            color="#127a55", fontsize=9.5, va="top")
    gain = mean[-1] - mean[-30] if len(mean) >= 30 else float("nan")
    i_mid = len(x) - 15
    ax.annotate(f"últimas 30 iteraciones:\n{gain:+,.0f} USD".replace(",", " "),
                xy=(x[i_mid], mean[i_mid]), xytext=(x[i_mid] - 420, mean[i_mid] - 2600),
                color="#8a5a00", fontsize=9.5, arrowprops=dict(arrowstyle="->", color="#8a5a00", lw=1))
    ax.set_xlabel("pasos de entrenamiento [miles]")
    ax.set_ylabel("utilidad por noche en entrenamiento [USD]")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, x[-1] * 1.13)
    fig.tight_layout()
    out = REPO / "Report" / "advisor_report" / "figures" / f"curvas_{preset}_{regime}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"{out}  seeds={M.shape[1]}  final mean={mean[-1]:,.0f}  gain last 30 it={gain:+,.0f}")
    return out


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) >= 3 else ("v2_medium_R1_kall", "lagged")))
