"""Figures: agent vs competitors (headline cell), from scripts/agent_vs_rivals.py output.

  data/figures/agente_vs_rivales_precios.png     mean posted price by day before arrival,
                                                 one panel per regime (ciego | completo)
  data/figures/agente_vs_rivales_resultados.png  final outcomes per hotel, ciego -> completo
                                                 (profit per night, occupancy)

Colors: validated categorical slots 1-4 (dataviz reference palette), fixed per hotel
across both figures; every series is direct-labelled (two slots are below 3:1 contrast).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "data" / "results"
FIG = REPO / "data" / "figures"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
HOTELS = [  # (key, Spanish label, color) in fixed order
    ("learner", "Agente (PPO)", "#2a78d6"),
    ("rms", "Hotel informado", "#eb6834"),
    ("shocked_pace", "Ritmo con choques", "#1baf7a"),
    ("matcher", "Igualación", "#eda100"),
]
REGIMES = [("blind", "Régimen ciego"), ("full", "Régimen completo")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def price_paths(paths: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (reg, title) in zip(axes, REGIMES):
        d = paths[paths.regime == reg].groupby(["hotel", "lead"]).price.mean().reset_index()
        ends = []
        for key, label, color in HOTELS:
            s = d[d.hotel == key].sort_values("lead", ascending=False)
            ax.plot(s.lead, s.price, color=color, linewidth=2, label=label)
            ends.append((float(s[s.lead == 1].price.iloc[0]), label, color))
        # direct labels at the arrival end, nudged apart to avoid collisions
        ends.sort()
        placed = []
        for y, label, color in ends:
            yy = y
            while any(abs(yy - q) < 9 for q in placed):
                yy += 9
            placed.append(yy)
            ax.plot([1, 0.6], [y, yy], color=GRID, linewidth=0.8)
            ax.text(0.5, yy, label, color=INK, fontsize=9, va="center", ha="left")
        ax.set_xlim(30, -6)
        ax.set_xticks([30, 25, 20, 15, 10, 5, 1])
        ax.set_xlabel("Días antes de la llegada")
        ax.set_title(title, loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel("Precio promedio publicado (USD)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), labelcolor=INK)
    fig.suptitle("Precios del agente y de sus competidores a lo largo de la ventana de reservas\n"
                 "Capacidad media (100 habitaciones), rivales informados; promedio de 200 noches y 3 semillas",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = FIG / "agente_vs_rivales_precios.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def outcomes(final: pd.DataFrame) -> Path:
    m = final.groupby(["regime", "hotel"])[["profit", "occupancy"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    specs = [("profit", "Utilidad por noche (USD)", lambda v: f"{v:,.0f}".replace(",", " ")),
             ("occupancy", "Ocupación final", lambda v: f"{100 * v:.0f}%")]
    ys = list(range(len(HOTELS)))[::-1]
    for ax, (col, xlabel, fmt) in zip(axes, specs):
        for y, (key, label, color) in zip(ys, HOTELS):
            a, b = m.loc[("blind", key), col], m.loc[("full", key), col]
            ax.plot([a, b], [y, y], color=GRID, linewidth=2, zorder=1)
            ax.scatter([a], [y], s=70, facecolor=SURFACE, edgecolor=color, linewidth=2, zorder=2)
            ax.scatter([b], [y], s=70, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
            right = max(a, b)
            ax.text(right, y + 0.28, f"{fmt(a)} → {fmt(b)}", color=INK2, fontsize=8.5, ha="right")
        ax.set_yticks(ys)
        ax.set_yticklabels([h[1] for h in HOTELS], color=INK)
        ax.set_ylim(-0.6, len(HOTELS) - 0.3)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    legend = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=SURFACE,
                         markeredgecolor=INK2, markeredgewidth=2, label="agente en régimen ciego"),
              plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=INK2,
                         label="agente en régimen completo")]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02), labelcolor=INK)
    fig.suptitle("Resultados finales por hotel cuando el agente pasa de ciego a completo\n"
                 "Capacidad media, rivales informados; promedio de 200 noches y 3 semillas",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = FIG / "agente_vs_rivales_resultados.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


REGIMES3 = [("blind", "Régimen ciego"), ("lagged", "Régimen rezagado"), ("full", "Régimen completo")]


def price_paths_3(paths: pd.DataFrame, figsize=(13, 4.3), suffix: str = "",
                  suptitle: bool = True) -> Path:
    """One panel per information regime: the agent next to its own three rivals."""
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
    for ax, (reg, title) in zip(axes, REGIMES3):
        d = paths[paths.regime == reg].groupby(["hotel", "lead"]).price.mean().reset_index()
        ends = []
        for key, label, color in HOTELS:
            s = d[d.hotel == key].sort_values("lead", ascending=False)
            ax.plot(s.lead, s.price, color=color, linewidth=2, label=label)
            ends.append((float(s[s.lead == 1].price.iloc[0]), label, color))
        ends.sort()
        placed = []
        for y, label, color in ends:
            yy = y
            while any(abs(yy - q) < 10 for q in placed):
                yy += 10
            placed.append(yy)
            ax.plot([1, 0.6], [y, yy], color=GRID, linewidth=0.8)
            ax.text(0.5, yy, label, color=INK, fontsize=8.5, va="center", ha="left")
        ax.set_xlim(30, -9)
        ax.set_xticks([30, 20, 10, 1])
        ax.set_xlabel("Días antes de la llegada")
        ax.set_title(title, loc="left", fontsize=11)
        style(ax)
    axes[0].set_ylabel("Precio promedio publicado (USD)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), labelcolor=INK)
    if suptitle:
        fig.suptitle("Precios del agente y de sus competidores en cada régimen de información\n"
                     "Capacidad media (100 habitaciones), rivales informados; promedio de 200 noches y 3 semillas",
                     x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = FIG / f"regimenes_precios{suffix}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def outcomes_3(final: pd.DataFrame, figsize=(13, 6.4), suffix: str = "",
               suptitle: bool = True) -> Path:
    """Rows: profit per night, occupancy. Columns: regime. Bars: the four hotels."""
    m = final.groupby(["regime", "hotel"])[["profit", "occupancy"]].mean()
    total = final.groupby(["regime", "seed_ckpt", "night"]).profit.sum().groupby("regime").mean()
    fig, axes = plt.subplots(2, 3, figsize=figsize, sharey="row")
    rows = [("profit", "Utilidad por noche (USD)", lambda v: f"{v / 1000:.1f}k"),
            ("occupancy", "Ocupación final", lambda v: f"{100 * v:.0f}%")]
    x = list(range(len(HOTELS)))
    for r, (col, ylabel, fmt) in enumerate(rows):
        for c, (reg, title) in enumerate(REGIMES3):
            ax = axes[r, c]
            vals = [m.loc[(reg, key), col] for key, _, _ in HOTELS]
            ax.bar(x, vals, width=0.7, color=[h[2] for h in HOTELS],
                   edgecolor=SURFACE, linewidth=2)
            for xi, v in zip(x, vals):
                ax.text(xi, v, fmt(v), ha="center", va="bottom", fontsize=8.5, color=INK2)
            ax.set_xticks(x)
            ax.set_xticklabels(["Agente", "Hotel\ninformado", "Ritmo con\nchoques", "Igualación"],
                               fontsize=8.5, color=INK)
            style(ax)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            if r == 0:
                ax.set_title(f"{title}\nmercado: {total[reg]:,.0f} USD/noche".replace(",", " "),
                             loc="left", fontsize=10.5)
            if c == 0:
                ax.set_ylabel(ylabel)
    axes[0, 0].yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    axes[1, 0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[1, 0].set_ylim(0, 1.08)
    if suptitle:
        fig.suptitle("Resultados finales de cada hotel según el régimen de información del agente\n"
                     "Capacidad media, rivales informados; promedio de 200 noches y 3 semillas",
                     x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1))
    out = FIG / f"regimenes_resultados{suffix}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def voi_map_es() -> Path:
    """Spanish version of the VOI heatmap (main 2x3 grid), sequential blue ramp."""
    import json
    from matplotlib.colors import LinearSegmentedColormap
    cells = json.loads((RES / "voi_map.json").read_text(encoding="utf-8"))["cells"]
    tights = [("loose", "Holgada\n150 hab."), ("medium", "Media\n100 hab."), ("tight", "Estrecha\n60 hab.")]
    rosters = [("R0", "Rivales no\ninformados (R0)"), ("R1", "Rivales\ninformados (R1)")]
    ramp = LinearSegmentedColormap.from_list(
        "azul", ["#f3f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    vmax = 10.0
    for i, (r, rlab) in enumerate(rosters):
        for j, (tk, _) in enumerate(tights):
            c = next(c for c in cells.values()
                     if c["roster"] == r and c["tightness"] == tk and c["sigma"] == "sigma_hat")
            v = 100 * c["voi"]["full"]
            bf = c["bootstrap_full"]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=ramp(min(v, vmax) / vmax),
                                       edgecolor=SURFACE, linewidth=3))
            dark = v > 5.5
            ax.text(j + 0.5, i + 0.42, f"{v:+.1f}%" + (" *" if c.get("material") else ""),
                    ha="center", va="center", fontsize=14, fontweight="bold",
                    color="#ffffff" if dark else INK)
            ax.text(j + 0.5, i + 0.72, f"[{100 * bf['ci_lo']:.1f}, {100 * bf['ci_hi']:.1f}]",
                    ha="center", va="center", fontsize=9,
                    color="#ffffff" if dark else INK2)
    ax.set_xlim(0, 3); ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5, 2.5]); ax.set_xticklabels([t[1] for t in tights], color=INK)
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels([r[1] for r in rosters], color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    fig.text(0.01, 0.02, "Valor de la información competitiva (VIC completo, % de la utilidad del agente ciego).\n"
             "* = valor material. Entre corchetes, intervalo de confianza del 95%.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    out = FIG / "vic_mapa_es.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out



# ---------------------------------------------------------------- both rival groups
# Every hotel has its own colour and label: the six rivals are six different hotels
# (three per market) and are never merged. Each market row shows the agent plus its
# own three rivals; each row's colour set was validated on ALL pairs (lines cross).
ROLE_HOTELS = {
    "v2_medium_R1": [("learner", "Agente (PPO)", "#2a78d6"),
                     ("rms", "Hotel informado (R1)", "#eb6834"),
                     ("shocked_pace", "Ritmo con choques (R1)", "#1baf7a"),
                     ("matcher", "Igualación (R1)", "#4a3aa7")],
    "v2_medium_R0": [("learner", "Agente (PPO)", "#2a78d6"),
                     ("pace", "Ritmo (R0)", "#e87ba4"),
                     ("matcher", "Igualación (R0)", "#008300"),
                     ("random", "Aleatorio (R0)", "#eda100")],
}
ROSTER_ROWS = [("v2_medium_R1", "R1: rivales informados"), ("v2_medium_R0", "R0: rivales no informados")]


def _row_legend(ax, preset, fontsize=9):
    """Legend for one market row, placed to the right of its last panel."""
    handles = [plt.Line2D([], [], color=c, linewidth=2.5, label=l) for _, l, c in ROLE_HOTELS[preset]]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
              labelcolor=INK, fontsize=fontsize, handlelength=1.6)


def price_grid(paths: dict, figsize=(12, 6.6), suffix: str = "") -> Path:
    """Rows: rival group. Columns: information regime. No labels inside the plot
    area (the shared legend below identifies every line)."""
    fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True, sharey=True)
    for r, (preset, rlabel) in enumerate(ROSTER_ROWS):
        df = paths[preset]
        for c, (reg, title) in enumerate(REGIMES3):
            ax = axes[r, c]
            style(ax)
            if reg not in set(df.regime):
                ax.text(15.5, 330, "sin corrida\n(rezagado solo en\nla celda principal)",
                        ha="center", va="center", fontsize=9, color=INK2)
            else:
                d = df[df.regime == reg].groupby(["hotel", "lead"]).price.mean().reset_index()
                for key, _, color in ROLE_HOTELS[preset]:
                    s = d[d.hotel == key].sort_values("lead", ascending=False)
                    ax.plot(s.lead, s.price, color=color, linewidth=2)
            ax.set_xlim(30, 1)
            ax.set_xticks([30, 20, 10, 1])
            if r == 0:
                ax.set_title(title, loc="left", fontsize=11)
            if r == 1:
                ax.set_xlabel("Días antes de la llegada")
            if c == 0:
                ax.set_ylabel(f"{rlabel}\nPrecio promedio (USD)")
        _row_legend(axes[r, 2], preset)
    fig.tight_layout()
    out = FIG / f"precios_rivales_todos{suffix}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def results_grid(finals: dict, figsize=(12, 6.2), suffix: str = "") -> Path:
    """Profit per night by hotel; rows: rival group, columns: regime.
    Bar label: profit (k USD) and final occupancy."""
    fig, axes = plt.subplots(2, 3, figsize=figsize, sharey=True)
    for r, (preset, rlabel) in enumerate(ROSTER_ROWS):
        df = finals[preset]
        m = df.groupby(["regime", "hotel"])[["profit", "occupancy"]].mean()
        tot = df.groupby(["regime", "seed_ckpt", "night"]).profit.sum().groupby("regime").mean()
        hotels = ROLE_HOTELS[preset]
        x = list(range(len(hotels)))
        for c, (reg, title) in enumerate(REGIMES3):
            ax = axes[r, c]
            style(ax)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_xlim(-0.6, len(hotels) - 0.4)
            ax.set_xticks(x)
            short = {"Agente (PPO)": "Agente", "Hotel informado (R1)": "Informado\n(R1)",
                     "Ritmo con choques (R1)": "Ritmo con\nchoques", "Igualación (R1)": "Igualación\n(R1)",
                     "Ritmo (R0)": "Ritmo\n(R0)", "Igualación (R0)": "Igualación\n(R0)",
                     "Aleatorio (R0)": "Aleatorio\n(R0)"}
            names = [short.get(h[1], h[1]) for h in hotels]
            ax.set_xticklabels(names, fontsize=8 if figsize[0] >= 10 else 7, color=INK)
            if reg not in set(df.regime):
                ax.text(1.5, 13000, "sin corrida\n(rezagado solo en\nla celda principal)",
                        ha="center", va="center", fontsize=9, color=INK2)
            else:
                vals = [m.loc[(reg, k), "profit"] for k, _, _ in hotels]
                occs = [m.loc[(reg, k), "occupancy"] for k, _, _ in hotels]
                ax.bar(x, vals, width=0.7, color=[h[2] for h in hotels], edgecolor=SURFACE, linewidth=2)
                for xi, v, o in zip(x, vals, occs):
                    ax.text(xi, v + 300, f"{v / 1000:.1f}k\n{100 * o:.0f}%", ha="center", va="bottom",
                            fontsize=8, color=INK2, linespacing=1.1)
                sep = "\n" if figsize[0] < 10 else "  ·  "
                title = f"{title}{sep}mercado {tot[reg] / 1000:.1f}k"
            ax.set_title(title if reg in set(df.regime) else REGIMES3[c][1], loc="left", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{rlabel}\nUtilidad por noche (USD)")
    axes[0, 0].yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
    axes[0, 0].set_ylim(0, 29000)
    fig.text(0.01, 0.005, "Sobre cada barra: utilidad por noche (miles de USD) y ocupación final. "
             "\u00abMercado\u00bb: utilidad total de los cuatro hoteles.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = FIG / f"resultados_rivales_todos{suffix}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> int:
    paths = pd.read_csv(RES / "agent_vs_rivals_paths_v2_medium_R1.csv")
    final = pd.read_csv(RES / "agent_vs_rivals_final_v2_medium_R1.csv")
    FIG.mkdir(parents=True, exist_ok=True)
    print(price_paths(paths))
    print(outcomes(final))
    if "lagged" in set(final.regime):
        print(price_paths_3(paths))
        print(outcomes_3(final))
        print(price_paths_3(paths, figsize=(9.5, 4.3), suffix="_slides", suptitle=False))
        print(outcomes_3(final, figsize=(9.5, 5.6), suffix="_slides", suptitle=False))
    print(voi_map_es())
    both_paths, both_finals = {}, {}
    for preset, _ in ROSTER_ROWS:
        fp = RES / f"agent_vs_rivals_paths_{preset}.csv"
        if fp.exists():
            both_paths[preset] = pd.read_csv(fp)
            both_finals[preset] = pd.read_csv(RES / f"agent_vs_rivals_final_{preset}.csv")
    if len(both_paths) == 2:
        print(price_grid(both_paths))
        print(results_grid(both_finals))
        print(price_grid(both_paths, figsize=(10.2, 5.0), suffix="_slides"))
        print(results_grid(both_finals, figsize=(8.6, 5.2), suffix="_slides"))
    # untruncated replays (rivals keep selling after the agent sells out; pre-registration §12 E4)
    unt = {p: RES / f"agent_vs_rivals_final_{p}_untrunc.csv" for p, _ in ROSTER_ROWS}
    if all(f.exists() for f in unt.values()):
        finals_u = {p: pd.read_csv(f) for p, f in unt.items()}
        print(results_grid(finals_u, figsize=(8.6, 5.2), suffix="_slides_untrunc"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
