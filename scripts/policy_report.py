"""What the policies are and how they behave against the hotel's constraints (advisor, 2026-10-24).

Descriptive analysis of existing results (no training):
  1. policy maps and reaction to rival prices of PPO no tune / tune (from scripts/policy_probe.py);
  2. price paths on a strong and a weak night: agent, fair DLP and SAA, rules and the oracle;
  3. a depth-3 decision tree distilled from the tuned agent, printed as rules and evaluated as a policy;
  4. constraint audit and risk (VaR, CVaR) of every policy: every recorded price path is replayed on its
     fixed-customer night (exact: same customers, deterministic rivals), recording daily sales.
Outputs: Report/advisor_report/figures/politica_*.png, HPC/results/policy/{audit.csv,report.md}
Usage: python scripts/policy_report.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
POL = RES / "policy"
FIG = REPO / "Report" / "advisor_report" / "figures"
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
TITLES = {"v2_medium_R1_kall": "100 habitaciones, rivales informados", "v2_loose_R1_kall": "150 habitaciones, rivales informados",
          "v2_tight_R1_kall": "60 habitaciones, rivales informados", "v2_medium_R0_kall": "100 habitaciones, rivales no informados",
          "v2_loose_R0_kall": "150 habitaciones, rivales no informados", "v2_tight_R0_kall": "60 habitaciones, rivales no informados"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLS = ["policy", "regime", "seed", "seed_id", "profit", "path"]
RULES = {"Fixed best": "mejor fijo", "Pace rule": "ritmo", "Matcher rule": "igualación",
         "Undercutter rule": "subcotizar", "Empirical replay": "ruta real NYC"}


# ------------------------------------------------------------------ replays
def crn_cfg(preset: str):
    from revpar.market.config import get_preset  # noqa: PLC0415
    c = get_preset(preset, information_regime="lagged")
    return replace(c, market=replace(c.market, crn=True))


def replay(args):
    """(preset, policy, seed, night, path) -> daily record of the learner."""
    preset, name, seed, night, path = args
    from revpar.market.env import CompetitiveHotelMarketEnv  # noqa: PLC0415
    from revpar.market.oracle import _price_to_action  # noqa: PLC0415
    cfg = crn_cfg(preset)
    env = CompetitiveHotelMarketEnv(cfg)
    env.reset(seed=night)
    li = env.learner_idx
    cap0 = env.hotels[li].capacity
    prices, sales, profit, done, k = [], [], 0.0, False, 0
    while not done:
        p = float(path[min(k, len(path) - 1)])
        _, _, done, _, info = env.step(_price_to_action(env, p))
        prices.append(p)
        sales.append(info["sales"][env.names[li]])
        profit += info["learner_profit"]
        k += 1
    sold = int(sum(sales))
    dp = np.abs(np.diff(prices)) if len(prices) > 1 else np.array([0.0])
    rel = dp / np.maximum(np.array(prices[:-1]) if len(prices) > 1 else np.array([1.0]), 1.0)
    return {"preset": preset, "policy": name, "seed": seed, "seed_id": night, "profit": profit,
            "days": len(prices), "sold_out": sold >= cap0, "sellout_day": (30 - len(prices) + 1) if sold >= cap0 else np.nan,
            "unsold": cap0 - sold, "occupancy": sold / cap0, "adr": (sum(p * s for p, s in zip(prices, sales)) / sold) if sold else np.nan,
            "at_min": float(np.mean(np.array(prices) <= 50.5)), "at_max": float(np.mean(np.array(prices) >= 499.5)),
            "mean_abs_change": float(dp.mean()), "p95_abs_change": float(np.quantile(dp, 0.95)), "max_abs_change": float(dp.max()),
            "share_change_gt20": float(np.mean(rel > 0.20)),
            "prices": json.dumps([round(x, 1) for x in prices]), "sales": json.dumps(sales)}


def paths_of(preset: str) -> list[tuple]:
    tasks = []
    pol = pd.read_csv(RES / "crn" / preset / "policies.csv", usecols=COLS)
    for key, name in RULES.items():
        g = pol[(pol.regime == "rule") & pol.policy.str.startswith(key)]
        tasks += [(preset, name, 0, int(n), json.loads(p)) for n, p in zip(g.seed_id, g.path)]
    g = pol[(pol.policy == "PPO") & (pol.regime == "lagged")]
    tasks += [(preset, "PPO no tune", int(s), int(n), json.loads(p)) for s, n, p in zip(g.seed, g.seed_id, g.path)]
    for space, label, name in (("ppo", "PPO-tuned", "PPO tune"), ("ppo_lstm", "PPO-LSTM", "PPO-LSTM")):
        f = RES / "crn_algos" / space / preset / "policies.csv"
        if f.exists():
            g = pd.read_csv(f, usecols=COLS)
            g = g[(g.policy == label) & (g.regime == "lagged")]
            tasks += [(preset, name, int(s), int(n), json.loads(p)) for s, n, p in zip(g.seed, g.seed_id, g.path)]
    plan = pd.read_csv(RES / "crn_planning" / preset / "policies.csv")
    for key, name in (("DLP (justo)", "DLP"), ("SAA (justo)", "SAA")):
        g = plan[plan.policy == key].drop_duplicates("seed_id")
        tasks += [(preset, name, 0, int(n), json.loads(p)) for n, p in zip(g.seed_id, g.path)]
    o = pd.read_csv(RES / "crn" / preset / "oracle.csv").drop_duplicates("seed_id")
    tasks += [(preset, "oráculo", 0, int(n), json.loads(p)) for n, p in zip(o.seed_id, o.path)]
    return tasks


# ------------------------------------------------------------------ figures
SHOW = {"PPO no tune": "PPO de referencia", "PPO tune": "PPO afinado"}   # Spanish display names

def fig_map(preset: str) -> Path:
    m = pd.read_csv(POL / preset / "map.csv")
    typ = pd.read_csv(POL / preset / "typical.csv")
    fams = ["PPO no tune", "PPO tune"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    vmin, vmax = m.price.quantile(0.02), m.price.quantile(0.98)
    for ax, fam in zip(axes, fams):
        g = m[m.family == fam].pivot_table(index="cap_frac", columns="t", values="price")
        g = g[sorted(g.columns, reverse=True)]
        im = ax.imshow(g.to_numpy(), origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax,
                       extent=[30.5, 0.5, g.index.min() * 100, g.index.max() * 100])
        tp = typ[typ.family == fam].sort_values("t", ascending=False)
        ax.plot(tp.t, tp.f1 * 100, color="white", lw=2.2, ls="--")
        ax.set_title(SHOW.get(fam, fam), loc="left", fontsize=11.5)
        ax.set_xlabel("días para la llegada")
        ax.set_xlim(30.5, 0.5)
    axes[0].set_ylabel("habitaciones libres [%]")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("precio elegido [USD]")
    fig.text(0.01, -0.06, "línea discontinua: trayectoria típica de habitaciones libres · demás variables en su valor típico de cada día "
             "· mediana de 30 semillas", fontsize=8.5, color=MUTED)
    out = FIG / f"politica_mapa_{preset}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_rivals(preset: str) -> Path:
    r = pd.read_csv(POL / preset / "rivals.csv")
    dec = pd.read_csv(POL / preset / "decisions.csv")        # last observation = yesterday's rival median, scaled
    dec["rival"] = 50.0 + dec[[c for c in dec.columns if c.startswith("f")][-1]] * 450.0
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    cols = {"PPO no tune": "#2a78d6", "PPO tune": "#1baf7a"}
    for ax, t in zip(axes, (20, 7)):
        lo, hi = dec.loc[dec.t == t, "rival"].quantile([0.05, 0.95])   # outside: the probe extrapolates
        for a, b in ((100, lo), (hi, 450)):
            ax.axvspan(a, b, color="#efeee9", zorder=0, lw=0)
        for fam, c in cols.items():
            g = r[(r.family == fam) & (r.t == t)]
            ax.fill_between(g.rival_price, g.p25, g.p75, color=c, alpha=0.18, lw=0)
            ax.plot(g.rival_price, g.price, color=c, lw=2.2, label=SHOW.get(fam, fam))
        ax.plot([100, 450], [100, 450], color=MUTED, lw=1, ls=":", label="igualar a los rivales")
        ax.set_title(f"{t} días para la llegada", loc="left", fontsize=11)
        ax.set_xlabel("precio de los rivales ayer [USD]")
        ax.grid(color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("precio elegido [USD]")
    axes[0].legend(frameon=False, fontsize=9.5)
    fig.text(0.01, -0.02, "habitaciones libres y ventas en su valor típico de ese día · banda: semillas 25-75% · "
             "gris: precios de los rivales fuera del 90% central observado en las noches de prueba", fontsize=8.5, color=MUTED)
    out = FIG / f"politica_rivales_{preset}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_paths(preset: str, A: pd.DataFrame) -> Path:
    orc = A[A.policy == "oráculo"].set_index("seed_id")["profit"]
    nights = {"noche fuerte": orc.idxmax() if False else orc.sort_values().index[int(0.9 * len(orc))],
              "noche débil": orc.sort_values().index[int(0.1 * len(orc))]}
    show = [("PPO tune", "#1baf7a", "-", 2.4), ("DLP", INK, "--", 1.5), ("SAA", INK2, "-.", 1.5),
            ("ritmo", "#6b7b86", ":", 1.5), ("mejor fijo", "#6b7b86", "-", 1.0), ("oráculo", "#eda100", "-", 1.6)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    for j, (lab, n) in enumerate(nights.items()):
        for name, c, ls, lw in show:
            g = A[(A.policy == name) & (A.seed_id == n)]
            if g.empty:
                continue
            if name == "PPO tune":
                P = np.array([json.loads(x) + [np.nan] * (30 - len(json.loads(x))) for x in g.prices])
                S = np.array([np.cumsum(json.loads(x) + [0] * (30 - len(json.loads(x)))) for x in g.sales])
                pr, cs = np.nanmedian(P, axis=0), np.median(S, axis=0)
            else:
                p = json.loads(g.prices.iloc[0]); s = json.loads(g.sales.iloc[0])
                pr = np.array(p + [np.nan] * (30 - len(p))); cs = np.cumsum(s + [0] * (30 - len(s)))
            days = np.arange(30, 0, -1)
            axes[0, j].plot(days, pr, color=c, ls=ls, lw=lw, label=SHOW.get(name, name))
            axes[1, j].plot(days, cs, color=c, ls=ls, lw=lw)
        axes[0, j].set_title(f"{lab} (oráculo {orc.loc[n]:,.0f} USD)".replace(",", " "), loc="left", fontsize=11)
        axes[1, j].set_xlabel("días para la llegada")
        for ax in axes[:, j]:
            ax.set_xlim(30.5, 0.5)
            ax.grid(color=GRID, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("precio [USD]")
    axes[1, 0].set_ylabel("habitaciones vendidas")
    axes[0, 0].legend(frameon=False, fontsize=9, ncol=2)
    fig.text(0.01, -0.01, "PPO afinado: mediana de 30 semillas · mismas noches y clientes para todas las políticas", fontsize=8.5, color=MUTED)
    out = FIG / f"politica_trayectorias_{preset}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ distilled tree
# own price yesterday is left out: the agent moves its price gradually, so yesterday's price alone predicts
# today's and the tree would say nothing about what drives the price
FEATS = ["días para la llegada", "habitaciones libres (%)", "ventas últimos 3 días", "precio rival ayer (mediana)"]


def tree_features(df: pd.DataFrame, lo=50.0, hi=500.0) -> np.ndarray:
    sales = [c for c in df.columns if c.startswith("f")][3:6]
    return np.column_stack([df["t"], df["f1"] * 100, df[sales].sum(axis=1) * 100,
                            lo + df[[c for c in df.columns if c.startswith("f")][-1]] * (hi - lo)])


class TreePolicy:
    def __init__(self, tree):
        self.tree = tree

    def reset(self, obs, info):
        pass

    def act(self, env, obs, info) -> float:
        lo, hi = env.mkt.price_min, env.mkt.price_max
        o = np.asarray(obs)
        x = [[env.t, o[1] * 100, o[3:3 + env.window].sum() * 100, lo + o[-1] * (hi - lo)]]
        return float(self.tree.predict(x)[0])


def distil(preset: str, A: pd.DataFrame) -> dict:
    from sklearn.tree import DecisionTreeRegressor, export_text  # noqa: PLC0415
    from revpar.market.oracle import evaluate  # noqa: PLC0415
    d = pd.read_csv(POL / preset / "decisions.csv")
    X, y = tree_features(d), d["price"].to_numpy()
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=0).fit(X, y)
    r2 = tree.score(X, y)
    cfg = crn_cfg(preset)
    per: list[float] = []
    evaluate(cfg, TreePolicy(tree), [70_000 + i for i in range(200)], collect=per)
    agent = A[A.policy == "PPO tune"].groupby("seed")["profit"].mean().mean()
    rules = export_text(tree, feature_names=FEATS, decimals=0)
    return {"r2": r2, "tree_profit": float(np.mean(per)), "agent_profit": float(agent), "rules": rules, "tree": tree}


# ------------------------------------------------------------------ risk table
def risk_table(A: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (preset, name), g in A.groupby(["preset", "policy"]):
        per_seed = []
        for _, s in g.groupby("seed"):
            v = np.sort(s["profit"].to_numpy())
            per_seed.append({"mean": v.mean(), "VaR10": np.quantile(v, 0.10), "CVaR10": v[:max(1, len(v) // 10)].mean(),
                             "VaR5": np.quantile(v, 0.05), "CVaR5": v[:max(1, len(v) // 20)].mean()})
        P = pd.DataFrame(per_seed)
        rows.append({"preset": preset, "policy": name, "seeds": len(P), **P.mean().round(0).to_dict(),
                     "occupancy": g["occupancy"].mean(), "adr": g["adr"].mean(), "sold_out": g["sold_out"].mean(),
                     "sellout_day": g["sellout_day"].mean(), "unsold": g["unsold"].mean(),
                     "at_min": g["at_min"].mean(), "at_max": g["at_max"].mean(),
                     "mean_abs_change": g["mean_abs_change"].mean(), "p95_abs_change": g["p95_abs_change"].mean(),
                     "max_abs_change": g["max_abs_change"].max(), "share_change_gt20": g["share_change_gt20"].mean()})
    return pd.DataFrame(rows)


def main() -> int:
    POL.mkdir(parents=True, exist_ok=True)
    tasks = [t for p in CELLS for t in paths_of(p)]
    print(f"replaying {len(tasks)} recorded nights", flush=True)
    with ProcessPoolExecutor(max_workers=24) as ex:
        A = pd.DataFrame(list(ex.map(replay, tasks, chunksize=200)))
    # validation: replayed profit vs recorded profit
    rec = []
    for p in CELLS:
        pol = pd.read_csv(RES / "crn" / p / "policies.csv", usecols=["policy", "regime", "seed", "seed_id", "profit"])
        g = pol[(pol.policy == "PPO") & (pol.regime == "lagged")].assign(policy="PPO no tune")
        rec.append(g.assign(preset=p))
    R = pd.concat(rec).merge(A, on=["preset", "policy", "seed", "seed_id"], suffixes=("_rec", ""))
    gap = float((R.profit - R.profit_rec).abs().max())
    A.drop(columns=["prices", "sales"]).to_csv(POL / "replays.csv.gz", index=False, compression="gzip")
    T = risk_table(A)
    T.to_csv(POL / "audit.csv", index=False)
    md = ["# Policies and constraints (advisor, 2026-10-24)", "",
          f"Replay check: largest difference between replayed and recorded profit {gap:.2f} USD per night "
          f"(PPO no tune, {len(R)} nights).", ""]
    for p in CELLS:
        t = T[T.preset == p].sort_values("mean", ascending=False)
        md += [f"## {TITLES[p]}", "",
               "| policy | mean | VaR10 | CVaR10 | VaR5 | CVaR5 | occ. | ADR | sold out | unsold rooms | days at $50 | days at $500 | mean abs. daily change | max change | days with change >20% |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            md.append(f"| {r.policy} | {r['mean']:,.0f} | {r.VaR10:,.0f} | {r.CVaR10:,.0f} | {r.VaR5:,.0f} | {r.CVaR5:,.0f} | "
                      f"{r.occupancy:.0%} | {r.adr:,.0f} | {r.sold_out:.0%} | {r.unsold:.1f} | {r.at_min:.1%} | {r.at_max:.1%} | "
                      f"{r.mean_abs_change:.1f} | {r.max_abs_change:.0f} | {r.share_change_gt20:.1%} |")
        md.append("")
    for p in ("v2_medium_R1_kall", "v2_loose_R0_kall"):
        print("figures", fig_map(p).name, fig_rivals(p).name, fig_paths(p, A[A.preset == p]).name, flush=True)
        dres = distil(p, A[A.preset == p])
        md += [f"## Decision tree distilled from PPO tune: {TITLES[p]}", "",
               f"Depth 3, fitted on {len(pd.read_csv(POL / p / 'decisions.csv')):,} decisions of the 30 tuned agents; "
               f"R² of the agent's prices {dres['r2']:.2f}. As a policy on the 200 test nights: "
               f"{dres['tree_profit']:,.0f} USD per night vs {dres['agent_profit']:,.0f} for the agents "
               f"({dres['tree_profit'] / dres['agent_profit']:.1%}).", "", "```", dres["rules"], "```", ""]
    (POL / "report.md").write_text("\n".join(md), encoding="utf-8")
    print("saved", POL / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
