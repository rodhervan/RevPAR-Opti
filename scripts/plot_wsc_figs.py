"""Figures for the WSC 2027 paper (English labels), and the numbers quoted with them.

  Report/wsc2027/figures/oracle_shares.pdf   share of the oracle's profit of every policy with the agent's
                                             information, by market (fixed customers, 200 test nights)
  Report/wsc2027/figures/worked_nights.pdf   recommended price (PPO reference, median of 30 seeds), pacing rule and
                                             best fixed price on the strong and weak night of the informed 100-room
                                             market (90th / 10th percentile of the oracle's profit); cumulative sales
Sources: HPC/results/crn/summary.csv, crn/<preset>/policies.csv and oracle.csv (logged paths, replayed exactly
in fixed-customer mode by scripts/policy_report.replay), crn_planning/<preset>/policies.csv, algos/report.json.
Usage : python scripts/plot_wsc_figs.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from plot_escrito_figs import MARKETS, oracle_shares, rows_y, style  # noqa: E402
from policy_report import GRID, INK, INK2, MUTED, RES, paths_of, replay  # noqa: E402

FIG = REPO / "Report" / "wsc2027" / "figures"
EN_MARKET = {"60 hab., informados": "60 rooms, informed", "100 hab., informados": "100 rooms, informed",
             "150 hab., informados": "150 rooms, informed", "60 hab., no informados": "60 rooms, uninformed",
             "100 hab., no informados": "100 rooms, uninformed", "150 hab., no informados": "150 rooms, uninformed"}
EN_POLICY = {"PPO de referencia": "PPO reference", "PPO afinado": "tuned PPO", "DLP justo": "equally informed DLP",
             "SAA50-3p justo": "equally informed SAA50-3p", "ritmo": "pacing", "mejor precio fijo": "best fixed price",
             "ruta real de NYC": "New York path"}          # the paper's names (WSC v4)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42})   # TrueType, no Type 3 (v0.3)


def fig_oracle() -> Path:
    d = oracle_shares().replace({"policy": EN_POLICY})
    look = {"PPO reference": ("#2a78d6", "o", 6.5), "tuned PPO": ("#1baf7a", "^", 6.5),
            "equally informed DLP": (INK, "s", 5), "equally informed SAA50-3p": (INK2, "D", 4.5),
            "pacing": (MUTED, "v", 5), "best fixed price": (MUTED, "|", 9), "New York path": (MUTED, "x", 5.5)}
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    y = rows_y()
    for k, (preset, _) in enumerate(MARKETS):
        g = d[d.preset == preset]
        ax.plot([g.share.min() * 100, g.share.max() * 100], [y[k]] * 2, color=GRID, lw=1.1, zorder=1)
    for name, (c, m, ms) in look.items():
        g = d[d.policy == name].set_index("preset").loc[[p for p, _ in MARKETS]]
        ax.plot(g.share * 100, y, ls="none", marker=m, ms=ms, color=c, mfc="none" if m == "v" else c, mew=1.3,
                label=name, zorder=3)
        if g.lo.notna().any():
            ax.hlines(y, g.lo * 100, g.hi * 100, color=c, lw=1.8, zorder=2)
    ax.set_yticks(y, [EN_MARKET[lab] for _, lab in MARKETS])
    ax.set_xlabel("share of the clairvoyant reference's profit [%]")
    ax.set_xlim(60, 90)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.40, -0.22), ncol=4, frameon=False, fontsize=8, handletextpad=0.3)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.97, bottom=0.36)
    out = FIG / "oracle_shares.pdf"
    fig.savefig(out)
    fig.savefig(FIG / "oracle_shares.png", dpi=300)       # for the Word copy
    plt.close(fig)
    return out


def night_records(preset: str = "v2_medium_R1_kall"):
    orc = pd.read_csv(RES / "crn" / preset / "oracle.csv").drop_duplicates("seed_id").set_index("seed_id")["profit"]
    s = orc.sort_values()
    nights = {"strong": int(s.index[int(0.9 * len(s))]), "weak": int(s.index[int(0.1 * len(s))])}
    keep = {"PPO no tune", "ritmo", "mejor fijo", "DLP"}
    tasks = [t for t in paths_of(preset) if t[1] in keep and t[3] in nights.values()]
    with ProcessPoolExecutor(max_workers=8) as ex:
        A = pd.DataFrame(list(ex.map(replay, tasks)))
    return nights, orc, A


def _series(g: pd.DataFrame):
    P = np.array([json.loads(x) + [np.nan] * (30 - len(json.loads(x))) for x in g.prices])
    S = np.array([np.cumsum(json.loads(x) + [0] * (30 - len(json.loads(x)))) for x in g.sales])
    return np.nanmedian(P, axis=0), np.median(S, axis=0)


def fig_nights() -> tuple[Path, dict]:
    nights, orc, A = night_records()
    show = [("PPO no tune", "recommended price (median of 30 seeds)", "#2a78d6", "-", 2.0),
            ("ritmo", "pacing rule", INK2, ":", 1.6), ("mejor fijo", "best fixed price", MUTED, "-", 1.0)]
    fig, axes = plt.subplots(2, 2, figsize=(4.7, 2.55), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    facts = {}
    for j, (lab, n) in enumerate(nights.items()):
        for name, label, c, ls, lw in show:
            g = A[(A.policy == name) & (A.seed_id == n)]
            pr, cs = _series(g)
            days = np.arange(30, 0, -1)
            axes[0, j].plot(days, pr, color=c, ls=ls, lw=lw, label=label)
            axes[1, j].plot(days, cs, color=c, ls=ls, lw=lw)
            sold = np.median([sum(json.loads(x)) for x in g.sales])
            facts[(lab, name)] = {"profit": float(g.profit.mean()), "sold": float(sold),
                                  "cap_days": float(np.median(g.days)), "p_first": float(pr[0]),
                                  "p_last": float(pr[~np.isnan(pr)][-1]), "p_min": float(np.nanmin(pr)),
                                  "p_max": float(np.nanmax(pr)), "sellout_frac": float(g.sold_out.mean())}
        d = A[(A.policy == "DLP") & (A.seed_id == n)]
        facts[(lab, "DLP")] = {"profit": float(d.profit.mean())}
        axes[0, j].set_title(f"{lab} night (clairvoyant {orc.loc[n]:,.0f} USD)", loc="left", fontsize=8)
        axes[1, j].set_xlabel("days to arrival")
        for ax in axes[:, j]:
            ax.set_xlim(30.5, 0.5)
            ax.grid(color=GRID, lw=0.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    axes[0, 0].set_ylabel("price [USD]")
    axes[1, 0].set_ylabel("rooms sold")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7, loc="upper center", ncol=3, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG / "worked_nights.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out, {"nights": nights, "oracle": {k: float(orc.loc[v]) for k, v in nights.items()},
                 "facts": {f"{a}|{b}": v for (a, b), v in facts.items()}}


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    print("saved", fig_oracle())
    out, info = fig_nights()
    print("saved", out)
    (FIG / "worked_nights_facts.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
