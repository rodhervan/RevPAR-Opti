"""Trade-off map of the §16 algorithms on the fixed-customer nights (pre-registration §15-§16).

One panel per base market (lagged agents): mean profit per night against the mean of the
worst 10% of nights, each learner at its seed mean with 95% intervals across seeds. The
learners differ by a few percent while the clairvoyant is 15-25% above them, so panels are
zoomed on the learners and the clairvoyant's profit is given in each panel title.

Sources: §14 PPO from HPC/results/crn/<preset>/policies.csv; each algorithm from
HPC/results/crn_algos/<space>/<preset>/policies.csv, or from a directory given with
--extra SPACE=DIR (e.g. a partial evaluation).
Output: Report/advisor_report/figures/mapa_algoritmos.png
Usage : python scripts/plot_algo_maps.py [--extra tqc=/path/to/crn_tqc]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CRN = REPO / "HPC" / "results" / "crn"
ALGOS = REPO / "HPC" / "results" / "crn_algos"
FIG = REPO / "Report" / "advisor_report" / "figures"
CELLS = [("v2_medium_R1_kall", "medio R1 (celda de tune)"), ("v2_loose_R1_kall", "holgado R1"),
         ("v2_tight_R1_kall", "estrecho R1"), ("v2_medium_R0_kall", "medio R0"),
         ("v2_loose_R0_kall", "holgado R0"), ("v2_tight_R0_kall", "estrecho R0")]
WORST = 20                                   # worst 10% of 200 nights
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# Learners in a fixed order (validated categorical palette; slot 4, yellow, is the clairvoyant
# in the §15 maps and is not reused). Shapes are a second encoding for colour-blind readers.
LEARNERS = [  # space, label in policies.csv, legend name, colour, marker
    ("hpc30", "PPO", "PPO no tune (§14)", "#2a78d6", "o"),
    ("ppo_lstm", "PPO-LSTM", "PPO con memoria (LSTM)", "#eb6834", "s"),
    ("ppo", "PPO-tuned", "PPO tune", "#1baf7a", "^"),
    ("sac", "SAC", "SAC", "#e87ba4", "D"),
    ("tqc", "TQC", "TQC", "#008300", "v"),
    ("dqn", "DQN", "DQN (precios de 10 USD)", "#6250d6", "P"),
]


def worst_mean(x: np.ndarray) -> float:
    return float(np.sort(x)[:WORST].mean())


def points(df: pd.DataFrame, label: str, regime: str = "lagged") -> dict | None:
    g = df[(df.policy == label) & (df.regime == regime)].drop_duplicates(["seed", "seed_id"])
    if g.empty:
        return None
    M = g.pivot_table(index="seed", columns="seed_id", values="profit").dropna().to_numpy()
    means, worst = M.mean(axis=1), np.array([worst_mean(m) for m in M])
    ci = lambda v: 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return {"seeds": len(M), "x": means.mean(), "y": worst.mean(), "ex": ci(means), "ey": ci(worst)}


# §17.1: planners with the agent's observations (rivals estimated); the rule-knowing SAA as an optimistic reference
PLANNER_ES = {"SAA (informado)": "SAA informado (ref. optimista)", "SAA (justo)": "SAA",
              "DLP (justo)": "DLP (precio sombra)", "miope (justo)": "miope"}
SHORT = {"hpc30": "PPO no tune", "ppo_lstm": "PPO con memoria (LSTM)", "ppo": "PPO tune",
         "sac": "SAC", "tqc": "TQC", "dqn": "DQN"}


def full_map(preset: str, learners: list[dict], partial: set[str]) -> Path:
    """§15-style map of one market: rules, every learner (lagged), the clairvoyant and the gap."""
    sys.path.insert(0, str(REPO / "scripts"))
    from analyze_crn import RULE, _box, _place, rule_label  # noqa: PLC0415

    pol = pd.read_csv(CRN / preset / "policies.csv", usecols=["policy", "regime", "seed", "seed_id", "profit"])
    orc = pd.read_csv(CRN / preset / "oracle.csv").drop_duplicates("seed_id")["profit"].to_numpy()
    o = {"x": orc.mean(), "y": worst_mean(orc)}
    best = max(learners, key=lambda r: r["x"])
    rules = []
    for name, g in pol[pol.regime == "rule"].groupby("policy"):
        M = g.pivot_table(index="seed", columns="seed_id", values="profit").to_numpy()
        rules.append({"name": rule_label(name), "x": M.mean(), "y": float(np.mean([worst_mean(m) for m in M]))})
    planners, ceiling = [], None
    fp = REPO / "HPC" / "results" / "crn_planning" / preset / "policies.csv"
    if fp.exists():                                  # §17 planners (deterministic: one value per night)
        dp = pd.read_csv(fp, usecols=["policy", "seed_id", "profit"]).drop_duplicates(["policy", "seed_id"])
        for name, g in dp.groupby("policy"):
            if len(g) < 200 or name not in PLANNER_ES:
                continue
            v = g["profit"].to_numpy()
            r = {"name": PLANNER_ES.get(name, name), "x": v.mean(), "y": worst_mean(v), "key": name}
            if name.startswith("miope"):
                rules.append(r)                      # far below: shown in the footer like the off-scale rules
            else:
                planners.append(r)
        ceiling = next((r for r in planners if r["key"] == "SAA (informado)"), None)
    shown_rules = [r for r in rules if r["x"] >= 0.8 * best["x"]]
    hidden = sorted((r for r in rules if r not in shown_rules), key=lambda r: -r["x"])

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(10.0, 6.8))
    pts = shown_rules + planners + learners + [o]
    xs, ys = [p["x"] for p in pts], [p["y"] for p in pts]
    padx, pady = 0.07 * (max(xs) - min(xs)), 0.10 * (max(ys) - min(ys))
    ax.set_xlim(min(xs) - padx, max(xs) + padx)
    ax.set_ylim(min(ys) - pady, max(ys) + 2.2 * pady)
    x0, y0 = ax.get_xlim()[0], ax.get_ylim()[0]
    ax.add_patch(plt.Rectangle((x0, y0), best["x"] - x0, best["y"] - y0, color="#eef0f3", zorder=0))
    for r in shown_rules:
        ax.plot(r["x"], r["y"], "o", ms=7, color=RULE, mec="white", mew=1.2, zorder=3)
    for r in planners:
        ax.plot(r["x"], r["y"], "p" if r is ceiling else "s", ms=10 if r is ceiling else 8, mfc="white",
                mec=INK, mew=1.6 if r is ceiling else 1.2, zorder=4)
    for r in learners:
        ax.errorbar(r["x"], r["y"], xerr=r["ex"], yerr=r["ey"], fmt=r["marker"], ms=9, color=r["colour"],
                    mec=INK, mew=0.8, ecolor=r["colour"], elinewidth=1.5, capsize=3, zorder=5)
    ax.plot(o["x"], o["y"], "D", ms=12, color="#eda100", mec="white", mew=1.5, zorder=6)
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    # one gap only: informed SAA is a heuristic, not a ceiling, so the gap is not split (evaluation 2026-10-24)
    ax.annotate("", xy=(o["x"] - 0.015 * span, best["y"]), xytext=(best["x"] + 0.03 * span, best["y"]),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8), zorder=2)

    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("utilidad media por noche [USD]   →   mejor")
    ax.set_ylabel("utilidad media del 10% de peores noches [USD]   →   mejor")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    foot = ("reglas en gris · agentes con precios de ayer, media de las semillas con intervalo de 95% · "
            "oráculo: conoce toda la noche")
    if planners:
        foot += ("\nplanificadores (cuadros blancos): mismas observaciones, rivales estimados"
                 " · SAA informado: conoce demanda y reglas rivales (referencia, no techo)")
    if partial:
        foot += "\nresultados parciales: " + ", ".join(SHORT[s] for s in sorted(partial))
    if hidden:
        foot += "\nfuera de escala, más abajo: " + ", ".join(f"{r['name']} ({r['x']:,.0f})".replace(",", " ") for r in hidden)
    fig.text(0.5, 0.01, foot.replace("$", r"\$"), ha="center", fontsize=8.5, color=MUTED)
    nfoot = foot.count("\n") + 1
    fig.tight_layout(rect=(0, 0.025 + 0.025 * nfoot, 1, 1))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    taken = [_box(ax, p["x"], p["y"], 9) for p in pts]
    for r in learners:   # keep labels off the whole error bars, not just the marker
        for t in np.linspace(-1, 1, 9):
            taken += [_box(ax, r["x"] + t * r["ex"], r["y"], 4), _box(ax, r["x"], r["y"] + t * r["ey"], 4)]
    from matplotlib.transforms import Bbox  # noqa: PLC0415
    a0, a1 = ax.transData.transform((best["x"], best["y"])), ax.transData.transform((o["x"], best["y"]))
    taken.append(Bbox([[a0[0], a0[1] - 5], [a1[0], a1[1] + 5]]))
    _place(ax, renderer, taken, "oráculo\n(previsión perfecta)", (o["x"], o["y"]),
           offsets=[(0, 26, "center"), (-14, 0, "right"), (0, -30, "center"), (-14, -24, "right")],
           leader=False, color="#8a5a00", fontsize=10)
    for r in sorted(learners, key=lambda r: -r["x"]):
        _place(ax, renderer, taken, SHORT[r["space"]], (r["x"], r["y"]), fontsize=10,
               color=INK, fontweight="bold" if r is best else "normal")
    for r in sorted(planners, key=lambda r: -r["x"]):
        _place(ax, renderer, taken, r["name"], (r["x"], r["y"]), fontsize=9.5, color=INK,
               fontweight="normal")
    gap = f"faltan {o['x'] - best['x']:,.0f} USD por noche".replace(",", " ")
    start = best["x"] + 0.04 * span                  # left-aligned, just right of the cluster
    _place(ax, renderer, taken, gap, (start, best["y"]),
           offsets=[(dx, dy, "left") for dx in (0, 60, 120) for dy in (-18, 14, -34, 30, -50, 46, -66, 62, -84, 80)],
           leader=False, color=INK2, fontsize=10)
    for r in sorted(shown_rules, key=lambda r: -r["x"]):
        _place(ax, renderer, taken, r["name"], (r["x"], r["y"]), fontsize=9.5, color=INK2)
    out = FIG / f"mapa_algos_{preset}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", action="append", default=[], help="SPACE=DIR with <preset>/policies.csv")
    args = ap.parse_args()
    extra = dict(e.split("=", 1) for e in args.extra)
    cols = ["policy", "regime", "seed", "seed_id", "profit"]
    per_market: dict[str, list[dict]] = {}

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    present, table = {}, []
    for ax, (preset, name) in zip(axes.flat, CELLS):
        orc = pd.read_csv(CRN / preset / "oracle.csv").drop_duplicates("seed_id")["profit"].to_numpy()
        for space, label, legend, colour, marker in LEARNERS:
            src = Path(extra[space]) if space in extra else (CRN if space == "hpc30" else ALGOS / space)
            f = src / preset / "policies.csv"
            if not f.exists():
                continue
            p = points(pd.read_csv(f, usecols=cols), label)
            if p is None:
                continue
            ax.errorbar(p["x"], p["y"], xerr=p["ex"], yerr=p["ey"], fmt=marker, ms=9, color=colour,
                        mec=INK, mew=0.8, ecolor=colour, elinewidth=1.6, capsize=3, zorder=4)
            per_market.setdefault(preset, []).append({**p, "space": space, "colour": colour, "marker": marker})
            lg, c, m, seeds = present.get(space, (legend, colour, marker, []))
            present[space] = (lg, c, m, seeds + [p["seeds"]])
            table.append({"market": preset, "learner": legend, "seeds": p["seeds"], "mean": round(p["x"]),
                          "worst10": round(p["y"]), "share_of_clairvoyant": round(p["x"] / orc.mean(), 3)})
        ax.set_title(f"{name}\noráculo {orc.mean():,.0f} · peores noches {worst_mean(orc):,.0f}".replace(",", " "),
                     fontsize=10, color=INK, loc="left")
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.margins(0.18)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("utilidad media por noche [USD]  →  mejor")
    for ax in axes[:, 0]:
        ax.set_ylabel("media del 10% de peores noches [USD]  →  mejor")
    def seeds_txt(space, n):
        rng = f"{min(n)}" if min(n) == max(n) else f"{min(n)}-{max(n)}"
        return f"{rng} semillas" + (", parcial" if space in extra else "")
    handles = [plt.Line2D([], [], ls="", marker=m, ms=9, color=c, mec=INK, mew=0.8,
                          label=f"{lg}  ({seeds_txt(sp, n)})") for sp, (lg, c, m, n) in present.items()]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 3), frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "agentes con precios de ayer (rezagado) · mismas 200 noches con clientes fijos · "
             "barras: intervalo de 95% entre semillas · el oráculo queda fuera de escala, a la derecha",
             ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "mapa_algoritmos.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    for preset, learners in per_market.items():
        print("saved", full_map(preset, learners, set(extra) & {r["space"] for r in learners}))
    t = pd.DataFrame(table)
    t.to_csv(REPO / "HPC" / "results" / "algos" / "map_points.csv", index=False)
    print(t.to_string(index=False))
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
