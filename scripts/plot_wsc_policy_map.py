"""WSC 2027 figure: the price the PPO reference charges by days to arrival and share of rooms left (advisor's comment
on Section 7.3, 2026-11-08: Figure 4 of the Stage 2 summary, PPO reference panel only).

Same data and conventions as scripts/policy_map_all.py (HPC/results/policy/v2_medium_R1_kall/observed.csv and
observed_path.csv): every recorded price path of the 30 seeds on the 200 fixed-customer test nights replayed exactly;
cell = median price of the decisions in it, blank (grey) below MIN_N decisions; dashed line = median share of rooms
left by day; colour scale = the whole action range, 50-500 USD. Prints the monotonicity check quoted in the text.
Output: Report/wsc2027/figures/policy_map.pdf and .png (300 dpi, for the Word copy)
Usage : python scripts/plot_wsc_policy_map.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from policy_map_all import BINS, MIN_N, PRICE_RANGE  # noqa: E402

PRESET, POLICY = "v2_medium_R1_kall", "PPO no tune"
POL = REPO / "HPC" / "results" / "policy" / PRESET
FIG = REPO / "Report" / "wsc2027" / "figures"
SCALE = (150, 400)      # colour scale [USD]: the prices the agent charges, not the whole action range (WSC v4)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def main() -> int:
    cells = pd.read_csv(POL / "observed.csv")
    traj = pd.read_csv(POL / "observed_path.csv")
    g = cells[(cells.policy == POLICY) & (cells["size"] >= MIN_N)]
    tp = traj[traj.policy == POLICY].sort_values("t", ascending=False)

    r_left = [spearmanr(x["bin"], x["median"])[0] for _, x in g.groupby("t") if len(x) > 4]
    r_days = [spearmanr(x["t"], x["median"])[0] for _, x in g.groupby("bin") if len(x) > 4]
    print(f"price vs rooms left within a day: median rho {np.median(r_left):+.3f}, negative on "
          f"{np.sum(np.array(r_left) < 0)}/{len(r_left)} days")
    print(f"price vs days to arrival within a rooms-left bin: median rho {np.median(r_days):+.3f}, positive in "
          f"{np.sum(np.array(r_days) > 0)}/{len(r_days)} bins; decisions {int(g['size'].sum())}")

    M = np.full((len(BINS) - 1, 30), np.nan)
    for t, b, v in zip(g.t, g["bin"], g["median"]):
        M[int(b), 30 - int(t)] = v
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("#e6e5e0")
    fig, ax = plt.subplots(figsize=(4.3, 2.35))
    lo, hi = np.nanmin(M), np.nanmax(M)
    assert SCALE[0] <= lo and hi <= SCALE[1], (lo, hi)           # the scale must cover every cell drawn
    print(f"cell prices {lo:.0f}-{hi:.0f} USD; colour scale {SCALE[0]}-{SCALE[1]} USD (action range "
          f"{PRICE_RANGE[0]}-{PRICE_RANGE[1]})")
    im = ax.imshow(np.ma.masked_invalid(M), origin="lower", aspect="auto", cmap=cmap, vmin=SCALE[0],
                   vmax=SCALE[1], extent=[30.5, 0.5, 0, 100])
    ax.plot(tp.t, tp.left * 100, color="white", lw=1.4, ls="--", label="typical rooms left")
    ax.set_xlim(30.5, 0.5)
    ax.set_xticks([30, 25, 20, 15, 10, 5, 1])
    ax.set_xlabel("days to arrival")
    ax.set_ylabel("rooms left [%]")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, ticks=np.arange(SCALE[0], SCALE[1] + 1, 50), pad=0.02, fraction=0.05)
    cb.set_label("price charged [USD]")
    cb.outline.set_visible(False)
    fig.tight_layout(pad=0.3)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FIG / f"policy_map.{ext}", **kw)
    plt.close(fig)
    print("saved", FIG / "policy_map.pdf", "and .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
