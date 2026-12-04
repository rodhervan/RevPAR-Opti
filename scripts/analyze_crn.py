"""Analysis of the fixed-customer evaluation with the clairvoyant reference (pre-registration §15).

Per market (HPC/results/crn/<preset>/): each policy's mean profit per night, mean profit
of its worst 10% of nights, share of the clairvoyant's profit and gap in USD per night
(two-level bootstrap: training seeds, then nights, paired with the clairvoyant), and a
trade-off figure (mean vs worst-10% nights).

Outputs: HPC/results/crn/report.md, HPC/results/crn/summary.csv,
         Report/advisor_report/figures/mapa_<preset>.png
Usage  : python scripts/analyze_crn.py [preset ...]   (default: every market found)
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results" / "crn"
FIG = REPO / "Report" / "advisor_report" / "figures"
B = 2000
WORST = 20                                    # worst 10% of 200 nights
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
NAVY, NAVY_L, GOLD, RED, RULE = "#184f95", "#9ec5f4", "#eda100", "#c0392b", "#6b7b86"
RULE_ES = {"ZI (floor)": "aleatorio", "Fixed $200": "fijo $200", "Fixed $260": "fijo $260",
           "Pace rule": "ritmo", "Matcher rule": "igualación", "Undercutter rule": "subcotizar",
           "Empirical replay": "ruta real NYC"}
REG_ES = {"blind": "ciego", "lagged": "rezagado", "full": "completo", "rms_only": "solo hotel informado",
          "no_rms": "sin hotel informado", "oracle": "conoce la demanda"}


def rule_label(name: str) -> str:
    if name.startswith("Fixed best"):
        return "mejor fijo " + name.split("(")[1].rstrip(")")
    return RULE_ES.get(name, name)


def worst_mean(x: np.ndarray, k: int = WORST) -> float:
    return float(np.sort(x)[:k].mean())


def load(preset: str):
    d = RES / preset
    pol = pd.read_csv(d / "policies.csv", usecols=["policy", "regime", "seed", "seed_id", "profit"])
    pol = pol.drop_duplicates(["policy", "regime", "seed", "seed_id"])
    orc = pd.read_csv(d / "oracle.csv").drop_duplicates("seed_id").set_index("seed_id")["profit"].sort_index()
    return pol, orc


def share_ci(M: np.ndarray, o: np.ndarray, rng) -> tuple:
    """M: seeds x nights; o: nights. Share of the clairvoyant and gap in USD, two-level bootstrap."""
    n = M.shape[1]
    sh, gp = np.empty(B), np.empty(B)
    for i in range(B):
        a = M[rng.integers(0, len(M), len(M))]
        idx = rng.integers(0, n, n)
        sh[i] = a[:, idx].mean() / o[idx].mean()
        gp[i] = o[idx].mean() - a[:, idx].mean()
    q = lambda v: tuple(np.quantile(v, [0.025, 0.975]))
    return M.mean() / o.mean(), *q(sh), o.mean() - M.mean(), *q(gp)


def analyse(preset: str) -> list[dict]:
    pol, orc = load(preset)
    nights = orc.index.to_numpy()
    o = orc.to_numpy()
    rows = [{"preset": preset, "policy": "clarividente", "regime": "", "seeds": 1,
             "mean": o.mean(), "worst10": worst_mean(o), "share": 1.0}]
    rng = np.random.default_rng(zlib.crc32(preset.encode()))
    for (p, r), g in pol.groupby(["policy", "regime"]):
        M = g.pivot_table(index="seed", columns="seed_id", values="profit")[nights].to_numpy()
        s, slo, shi, gap, glo, ghi = share_ci(M, o, rng)
        rows.append({"preset": preset, "policy": p if p == "PPO" else rule_label(p), "regime": r if p == "PPO" else "regla",
                     "seeds": len(M), "mean": M.mean(), "worst10": float(np.mean([worst_mean(m) for m in M])),
                     "share": s, "share_lo": slo, "share_hi": shi, "gap": gap, "gap_lo": glo, "gap_hi": ghi,
                     "seed_means": M.mean(axis=1).tolist(), "seed_worst": [worst_mean(m) for m in M]})
    figure(preset, rows)
    return rows


OFFSETS = [(9, 0, "left"), (-9, 0, "right"), (6, 11, "left"), (6, -11, "left"), (-6, 11, "right"), (-6, -11, "right"),
           (0, 14, "center"), (0, -14, "center"), (24, 20, "left"), (24, -20, "left"), (-24, 20, "right"),
           (-24, -20, "right"), (36, 36, "left"), (-36, 36, "right"), (36, -36, "left"), (-36, -36, "right"),
           (50, 0, "left"), (-50, 0, "right"), (0, 44, "center"), (0, -44, "center")]


def _box(ax, x, y, r=7):
    """Display-space box around a data point (to keep labels off the markers)."""
    from matplotlib.transforms import Bbox
    px, py = ax.transData.transform((x, y))
    return Bbox([[px - r, py - r], [px + r, py + r]])


def _place(ax, renderer, taken, text, xy, offsets=OFFSETS, leader=True, **kw):
    """Annotate at the first offset whose label overlaps no taken box and stays inside the axes.
    The label is measured without a leader line; the line is attached once the spot is accepted."""
    frame = ax.get_window_extent(renderer)
    chosen = offsets[0]
    for dx, dy, ha in offsets:
        a = ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", **kw)
        bb = a.get_window_extent(renderer)
        a.remove()
        inside = frame.x0 <= bb.x0 and bb.x1 <= frame.x1 and frame.y0 <= bb.y0 and bb.y1 <= frame.y1
        if inside and not any(bb.overlaps(b) for b in taken):
            chosen = (dx, dy, ha)
            taken.append(bb.expanded(1.04, 1.2))
            break
    dx, dy, ha = chosen
    lead = {"arrowprops": dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkA=1, shrinkB=5)} if leader and np.hypot(dx, dy) > 10 else {}
    return ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", **lead, **kw)


def figure(preset: str, rows: list[dict]) -> None:
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    orc = next(r for r in rows if r["policy"] == "clarividente")
    agent = next((r for r in rows if r["policy"] == "PPO" and r["regime"] == "lagged"), None)
    agent = agent or next(r for r in rows if r["policy"] == "PPO")
    others = [r for r in rows if r["policy"] == "PPO" and r is not agent and r["regime"] in ("blind", "full")]
    # rules far below the agent would squash the view: shown in the table and named in the footer
    allrules = [r for r in rows if r["regime"] == "regla"]
    rules = [r for r in allrules if r["mean"] >= 0.8 * agent["mean"]]
    hidden = [r for r in allrules if r not in rules]

    shown = rules + others + [agent, orc]
    xs = [r["mean"] for r in shown] + agent["seed_means"]
    ys = [r["worst10"] for r in shown] + agent["seed_worst"]
    padx, pady = 0.07 * (max(xs) - min(xs)), 0.10 * (max(ys) - min(ys))
    ax.set_xlim(min(xs) - padx, max(xs) + padx)
    ax.set_ylim(min(ys) - pady, max(ys) + 2.2 * pady)
    x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
    # region the agent beats on both axes
    ax.add_patch(plt.Rectangle((x0, y0), agent["mean"] - x0, agent["worst10"] - y0, color="#eef0f3", zorder=0))

    for r in rules:
        ax.plot(r["mean"], r["worst10"], "o", ms=7, color=RULE, mec="white", mew=1.2, zorder=3)
    for r in others:
        ax.plot(r["mean"], r["worst10"], "s", ms=7, color=NAVY_L, mec=NAVY, mew=1, zorder=4)
    ax.scatter(agent["seed_means"], agent["seed_worst"], s=22, color=NAVY_L, edgecolor="white", lw=0.6, zorder=4)
    sm, sw = np.array(agent["seed_means"]), np.array(agent["seed_worst"])
    ex = 1.96 * sm.std(ddof=1) / np.sqrt(len(sm))
    ey = 1.96 * sw.std(ddof=1) / np.sqrt(len(sw))
    ax.errorbar(agent["mean"], agent["worst10"], xerr=ex, yerr=ey, fmt="o", ms=11, color=NAVY, ecolor=NAVY,
                elinewidth=2, capsize=5, zorder=5)
    ax.plot(orc["mean"], orc["worst10"], "D", ms=12, color=GOLD, mec="white", mew=1.5, zorder=6)
    gap = orc["mean"] - agent["mean"]
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    ax.annotate("", xy=(orc["mean"] - 0.015 * span, agent["worst10"]),
                xytext=(agent["mean"] + 0.03 * span, agent["worst10"]),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.8), zorder=2)

    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("utilidad media por noche [USD]   →   mejor")
    ax.set_ylabel("utilidad media del 10% de peores noches [USD]   →   mejor")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    foot = "reglas en gris · agente con precios de ayer, 30 semillas · clarividente: conoce toda la noche"
    if hidden:
        foot += "\nfuera de escala, más abajo: " + ", ".join(
            f"{r['policy']} ({r['mean']:,.0f})".replace(",", " ") for r in sorted(hidden, key=lambda r: -r["mean"]))
    fig.text(0.5, 0.01, foot, ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05 if hidden else 0.03, 1, 1))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    taken = [_box(ax, r["mean"], r["worst10"], 14 if r is agent else 8) for r in shown]
    taken += [_box(ax, x, y, 4) for x, y in zip(agent["seed_means"], agent["seed_worst"])]
    from matplotlib.transforms import Bbox
    a0, a1 = ax.transData.transform((agent["mean"], agent["worst10"])), ax.transData.transform((orc["mean"], agent["worst10"]))
    taken.append(Bbox([[a0[0], a0[1] - 5], [a1[0], a1[1] + 5]]))           # the arrow
    mid = ((agent["mean"] + orc["mean"]) / 2, agent["worst10"])
    _place(ax, renderer, taken, f"faltan {gap:,.0f} USD por noche".replace(",", " "), mid,
           offsets=[(0, -18, "center"), (0, 8, "center"), (0, -34, "center"), (0, 22, "center")],
           leader=False, color=RED, fontsize=10.5)
    _place(ax, renderer, taken, "clarividente\n(previsión perfecta)", (orc["mean"], orc["worst10"]),
           offsets=[(0, 26, "center"), (-14, 0, "right"), (0, -30, "center"), (-14, -24, "right")],
           leader=False, color="#8a5a00", fontsize=10)
    _place(ax, renderer, taken, "EL AGENTE", (agent["mean"], agent["worst10"]),
           offsets=[(-16, 24, "right"), (-16, -30, "right"), (0, 34, "center"), (0, -40, "center"),
                    (-30, 44, "right"), (-30, -50, "right")], fontsize=12, fontweight="bold", color=NAVY)
    for r in others:
        _place(ax, renderer, taken, f"agente {REG_ES[r['regime']]}", (r["mean"], r["worst10"]),
               fontsize=9.5, color=NAVY)
    for r in sorted(rules, key=lambda r: -r["mean"]):
        _place(ax, renderer, taken, r["policy"], (r["mean"], r["worst10"]), fontsize=9.5, color=INK2)
    i_far = int(np.argmax(np.hypot(sm - agent["mean"], sw - agent["worst10"])))
    _place(ax, renderer, taken, "cada semilla", (sm[i_far], sw[i_far]), fontsize=9, color="#5a7fae")

    fig.savefig(FIG / f"mapa_{preset}.png", dpi=200)
    plt.close(fig)


def main() -> int:
    presets = sys.argv[1:] or sorted(p.name for p in RES.iterdir() if (p / "oracle.csv").exists())
    allrows = []
    for p in presets:
        allrows += analyse(p)
        print(f"{p}: done", flush=True)
    df = pd.DataFrame(allrows).drop(columns=["seed_means", "seed_worst"], errors="ignore")
    df.to_csv(RES / "summary.csv", index=False)
    md = ["# Clairvoyant reference (pre-registration §15)", "",
          "Fixed-customer mode, 200 nights. Share = policy profit / clairvoyant profit; gap in USD per night. "
          "Intervals: two-level bootstrap (training seeds, then nights), paired with the clairvoyant.", ""]
    for p, g in df.groupby("preset", sort=False):
        o = g[g.policy == "clarividente"].iloc[0]
        md += [f"## {p}  (clairvoyant {o['mean']:,.0f} per night; worst 10% of nights {o['worst10']:,.0f})", "",
               "| policy | regime | seeds | mean profit | worst 10% nights | share of clairvoyant | gap USD/night |",
               "|---|---|---|---|---|---|---|"]
        for _, r in g[g.policy != "clarividente"].sort_values("mean", ascending=False).iterrows():
            md.append(f"| {r.policy} | {r.regime} | {r.seeds} | {r['mean']:,.0f} | {r.worst10:,.0f} | "
                      f"{r.share:.1%} [{r.share_lo:.1%}, {r.share_hi:.1%}] | {r.gap:,.0f} [{r.gap_lo:,.0f}, {r.gap_hi:,.0f}] |")
        md.append("")
    (RES / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"saved {RES / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
