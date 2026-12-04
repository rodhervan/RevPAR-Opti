"""Two summary figures for the Spanish Stage 2 write-up (advisor, 2026-10-31).

  figures/oraculo_politicas.png  share of the oracle's profit for every policy with the agent's
                                 information, by market (fixed customers, 200 test nights)
  figures/algoritmos_ic.png      profit difference of each learner against the reference PPO,
                                 by market, with the 95% interval of HPC/results/algos/report.json

Sources: HPC/results/crn/summary.csv (rules, PPO, oracle), HPC/results/crn_planning/<preset>/
policies.csv (fair DLP and SAA), HPC/results/algos/report.json (learners, tuned PPO share).
Usage : python scripts/plot_escrito_figs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from policy_report import FIG, GRID, INK, INK2, MUTED, RES  # noqa: E402

# table order of the write-up: informed 60/100/150, then uninformed 60/100/150 (top to bottom)
MARKETS = [("v2_tight_R1_kall", "60 hab., informados"), ("v2_medium_R1_kall", "100 hab., informados"),
           ("v2_loose_R1_kall", "150 hab., informados"), ("v2_tight_R0_kall", "60 hab., no informados"),
           ("v2_medium_R0_kall", "100 hab., no informados"), ("v2_loose_R0_kall", "150 hab., no informados")]


def rows_y() -> np.ndarray:
    """Market rows from the top, with a gap between the informed and the uninformed block."""
    return -np.array([0, 1, 2, 3.6, 4.6, 5.6])


def style(ax) -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def oracle_shares() -> pd.DataFrame:
    s = pd.read_csv(RES / "crn" / "summary.csv")
    algos = json.load(open(RES / "algos" / "report.json", encoding="utf-8"))
    out = []
    for preset, _ in MARKETS:
        g = s[s.preset == preset]
        orc = g[g.policy == "clarividente"]["mean"].iloc[0]
        ppo = g[(g.policy == "PPO") & (g.regime == "lagged")].iloc[0]
        out.append((preset, "PPO de referencia", ppo.share, ppo.share_lo, ppo.share_hi))
        out.append((preset, "PPO afinado", algos["ppo"]["cells"][f"{preset}|lagged"]["share"]["algo"], np.nan, np.nan))
        p = pd.read_csv(RES / "crn_planning" / preset / "policies.csv").groupby("policy").profit.mean()
        out.append((preset, "DLP justo", p["DLP (justo)"] / orc, np.nan, np.nan))
        out.append((preset, "SAA justo", p["SAA (justo)"] / orc, np.nan, np.nan))
        if "SAA50-3p (justo)" in p:                    # main stochastic planner of the WSC paper (O3.2)
            out.append((preset, "SAA50-3p justo", p["SAA50-3p (justo)"] / orc, np.nan, np.nan))
        for pol, name in (("ritmo", "ritmo"), ("mejor fijo", "mejor precio fijo"), ("ruta real NYC", "ruta real de NYC")):
            r = g[g.policy.str.startswith(pol)].iloc[0]
            out.append((preset, name, r.share, np.nan, np.nan))
    return pd.DataFrame(out, columns=["preset", "policy", "share", "lo", "hi"])


def plot_oracle() -> Path:
    d = oracle_shares()
    # agents in colour, planners in ink, rules in muted grey; markers carry identity too
    look = {"PPO de referencia": ("#2a78d6", "o", 7.5), "PPO afinado": ("#1baf7a", "^", 7.5),
            "DLP justo": (INK, "s", 6), "SAA justo": (INK2, "D", 5.5),
            "ritmo": (MUTED, "v", 6), "mejor precio fijo": (MUTED, "|", 11), "ruta real de NYC": (MUTED, "x", 6.5)}
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = rows_y()
    for k, (preset, _) in enumerate(MARKETS):
        g = d[d.preset == preset]
        ax.plot([g.share.min() * 100, g.share.max() * 100], [y[k]] * 2, color=GRID, lw=1.2, zorder=1)
    for name, (c, m, ms) in look.items():
        g = d[d.policy == name].set_index("preset").loc[[p for p, _ in MARKETS]]
        mfc = "none" if m in ("v",) else c
        ax.plot(g.share * 100, y, ls="none", marker=m, ms=ms, color=c, mfc=mfc, mew=1.6, label=name, zorder=3)
        if g.lo.notna().any():
            ax.hlines(y, g.lo * 100, g.hi * 100, color=c, lw=2, zorder=2)
    ax.set_yticks(y, [lab for _, lab in MARKETS])
    ax.set_xlabel("fracción de la utilidad del oráculo [%]")
    ax.set_xlim(60, 90)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=4, frameon=False, fontsize=9, handletextpad=0.3)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.97, bottom=0.3)
    out = FIG / "oraculo_politicas.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_algos() -> Path:
    r = json.load(open(RES / "algos" / "report.json", encoding="utf-8"))
    panels = [("ppo_lstm", "PPO-LSTM"), ("ppo", "PPO afinado"), ("sac", "SAC"), ("tqc", "TQC"), ("dqn", "DQN")]
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 3.6), sharey=True, sharex=True)
    y = rows_y()
    for ax, (key, title) in zip(axes, panels):
        ax.axvspan(-1, 1, color="#f1f0eb", zorder=0)
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        for k, (preset, _) in enumerate(MARKETS):
            c = r[key]["cells"][f"{preset}|lagged"]
            m, lo, hi = (v * 100 for v in c["diff"])
            col = "#1baf7a" if lo > 0 and m >= 1 else ("#eb6834" if hi < 0 else INK2)
            ax.hlines(y[k], lo, hi, color=col, lw=2.2, zorder=2)
            ax.plot(m, y[k], "o", color=col, ms=6, zorder=3)
            if c["seeds"] < 30:
                ax.annotate(f"{c['seeds']} sem.", (hi, y[k]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=MUTED)
        ax.set_title(title, loc="left", fontsize=10.5)
        style(ax)
        ax.set_xlim(-14, 6)
        ax.set_xticks([-10, -5, 0, 5])
    axes[0].set_yticks(y, [lab for _, lab in MARKETS])
    fig.supxlabel("diferencia de utilidad frente a PPO de referencia [%]", fontsize=10, y=0.1)
    fig.text(0.01, 0.015, "punto: media sobre 30 semillas · barra: intervalo de 95% · franja gris: ±1%, "
             "el umbral de la regla · verde: mejor, naranja: peor", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.9, bottom=0.25, wspace=0.12)
    out = FIG / "algoritmos_ic.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> int:
    print(oracle_shares().assign(share=lambda d: (d.share * 100).round(1)).pivot(index="policy", columns="preset",
                                                                                     values="share").to_string())
    print("saved", plot_oracle())
    print("saved", plot_algos())
    return 0


if __name__ == "__main__":
    sys.exit(main())
