"""Observed policy maps for every policy (advisor, 2026-11-01): what price each policy actually charges
by days to arrival x share of rooms left, on the 200 fixed-customer test nights.

The probe maps (scripts/policy_probe.py) query a network at any state, so they exist only for neural
agents. Here every recorded price path (agents, planners, rules, oracle) is replayed exactly on its
night (same customers, deterministic rivals; scripts/policy_report.replay) to recover the rooms left
before each decision. Cell = median price over all decisions (all seeds and nights) that fall in it;
cells with fewer than MIN_N decisions are left blank, so the map shows only the states the policy
reaches. Dashed line: median share of rooms left by day. Colour scale: the whole action range (50-500 USD),
the same in every market.

By default only the RL agents are drawn. DLP and the pace rule (--all) come from one run (~20 decisions per
cell, against hundreds for the agents). The oracle is never a panel: it plans the whole night knowing its
customers, so its price by cell reflects which nights reach the cell, not a rule. --oracle draws its median
rooms-left path on the same nights on every panel (under discussion, not in the slides).

Output: HPC/results/policy/<preset>/observed.csv; Report/advisor_report/figures/politica_observada_<preset>.png
Usage : python scripts/policy_map_all.py [presets ...] [--workers 8] [--redraw] [--all] [--oracle]
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from policy_report import CELLS, COLS, FIG, INK, INK2, MUTED, POL, RES, TITLES, replay  # noqa: E402

MIN_N = 3
BINS = np.linspace(0, 1, 21)                    # share of rooms left, 5% bins
# panel name, source, label in the source file; fixed order across markets
PANELS = [("PPO no tune", "agent", "PPO"), ("PPO tune", "algo:ppo", "PPO-tuned"),
          ("PPO-LSTM", "algo:ppo_lstm", "PPO-LSTM"), ("SAC", "algo:sac", "SAC"), ("TQC", "algo:tqc", "TQC"),
          ("DQN", "algo:dqn", "DQN"), ("CQL (historial)", "algo:cql", "CQL"), ("DLP justo", "plan", "DLP (justo)"),
          ("ritmo", "rule", "Pace rule"), ("oráculo", "oracle", None)]
RL = {"PPO no tune", "PPO tune", "PPO-LSTM", "SAC", "TQC", "DQN", "CQL (historial)"}
ORACLE = "oráculo"                              # replayed for its path, never drawn as a panel
PRICE_RANGE = (50.0, 500.0)                     # action range, MarketConfig.price_min / price_max


def tasks_of(preset: str) -> tuple[list[tuple], list[float]]:
    tasks, recorded = [], []
    for name, src, label in PANELS:
        if src.startswith("algo:"):
            f = RES / "crn_algos" / src[5:] / preset / "policies.csv"
            if not f.exists():
                continue
            g = pd.read_csv(f, usecols=COLS)
            g = g[(g.policy == label) & (g.regime == "lagged")].drop_duplicates(["seed", "seed_id"])
            tasks += [(preset, name, int(s), int(n), json.loads(p)) for s, n, p in zip(g.seed, g.seed_id, g.path)]
            recorded += list(g.profit)
        elif src == "agent":
            g = pd.read_csv(RES / "crn" / preset / "policies.csv", usecols=COLS)
            g = g[(g.policy == label) & (g.regime == "lagged")].drop_duplicates(["seed", "seed_id"])
            tasks += [(preset, name, int(s), int(n), json.loads(p)) for s, n, p in zip(g.seed, g.seed_id, g.path)]
            recorded += list(g.profit)
        elif src == "plan":
            g = pd.read_csv(RES / "crn_planning" / preset / "policies.csv")
            g = g[g.policy == label].drop_duplicates("seed_id")
            tasks += [(preset, name, 0, int(n), json.loads(p)) for n, p in zip(g.seed_id, g.path)]
            recorded += list(g.profit)
        elif src == "rule":
            g = pd.read_csv(RES / "crn" / preset / "policies.csv", usecols=COLS)
            g = g[(g.regime == "rule") & g.policy.str.startswith(label)].drop_duplicates("seed_id")
            tasks += [(preset, name, 0, int(n), json.loads(p)) for n, p in zip(g.seed_id, g.path)]
            recorded += list(g.profit)
        else:
            g = pd.read_csv(RES / "crn" / preset / "oracle.csv").drop_duplicates("seed_id")
            tasks += [(preset, name, 0, int(n), json.loads(p)) for n, p in zip(g.seed_id, g.path)]
            recorded += list(g.profit)
    return tasks, recorded


def decisions(rec: dict, cap0: int) -> list[dict]:
    """One row per decision: days to arrival, share of rooms left before it, price."""
    prices, sales = json.loads(rec["prices"]), json.loads(rec["sales"])
    left, rows = cap0, []
    for k, (p, s) in enumerate(zip(prices, sales)):
        rows.append({"policy": rec["policy"], "t": 30 - k, "left": left / cap0, "price": p})
        left -= s
    return rows


def observe(preset: str, workers: int) -> pd.DataFrame:
    from policy_report import crn_cfg  # noqa: PLC0415
    from revpar.market.env import CompetitiveHotelMarketEnv  # noqa: PLC0415
    env = CompetitiveHotelMarketEnv(crn_cfg(preset))
    env.reset(seed=70_000)
    cap0 = env.hotels[env.learner_idx].capacity
    tasks, recorded = tasks_of(preset)
    with Pool(workers) as pool:
        recs = pool.map(replay, tasks, chunksize=200)
    gaps = pd.DataFrame({"policy": [t[1] for t in tasks], "gap": [abs(r["profit"] - p) for r, p in zip(recs, recorded)]})
    gap = gaps.gap.max()                                         # the replay must reproduce every night
    bad = gaps[gaps.gap > 0.01].groupby("policy").gap.agg(["size", "max"])
    if len(bad):
        print(f"{preset}: nights not reproduced exactly (of {len(gaps)}):\n{bad}", flush=True)
    rows = [d for r in recs for d in decisions(r, cap0)]
    df = pd.DataFrame(rows)
    out = POL / preset
    out.mkdir(parents=True, exist_ok=True)
    df["bin"] = np.clip(np.digitize(df.left, BINS) - 1, 0, len(BINS) - 2)
    cells = df.groupby(["policy", "t", "bin"]).price.agg(["median", "size"]).reset_index()
    cells.to_csv(out / "observed.csv", index=False)
    traj = df.groupby(["policy", "t"]).left.median().reset_index()
    traj.to_csv(out / "observed_path.csv", index=False)
    print(f"{preset}: {len(tasks)} nights replayed (largest profit gap {gap:.2f} USD), {len(df)} decisions", flush=True)
    return cells, traj


ES_NAMES = {"PPO no tune": "PPO de referencia", "PPO tune": "PPO afinado"}
EN_NAMES = {"PPO no tune": "PPO (reference)", "PPO tune": "PPO tuned", "CQL (historial)": "CQL (offline)"}


def en_title(preset: str) -> str:
    rooms = {"tight": 60, "medium": 100, "loose": 150}[preset.split("_")[1]]
    return f"{rooms} rooms, {'informed' if '_R1_' in preset else 'uninformed'} rivals"


def draw(preset: str, cells: pd.DataFrame, traj: pd.DataFrame, rl_only: bool = True, oracle: bool = False,
         en: bool = False) -> Path:
    names = [p[0] for p in PANELS if p[0] in set(cells.policy) and p[0] != ORACLE and (p[0] in RL or not rl_only)]
    orc = traj[traj.policy == ORACLE].sort_values("t", ascending=False)
    halo = [pe.withStroke(linewidth=3.2, foreground="white")]
    ncol = 4 if len(names) > 6 else 3
    nrow = int(np.ceil(len(names) / ncol))
    ok = cells[cells["size"] >= MIN_N]
    vmin, vmax = PRICE_RANGE
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol + 1.0, 2.75 * nrow + 0.6), sharex=True, sharey=True,
                             squeeze=False)
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("#efeee9")
    for ax, name in zip(axes.flat, names):
        g = ok[ok.policy == name]
        M = np.full((len(BINS) - 1, 30), np.nan)
        for t, b, v in zip(g.t, g["bin"], g["median"]):
            M[int(b), 30 - int(t)] = v
        im = ax.imshow(np.ma.masked_invalid(M), origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                       extent=[30.5, 0.5, 0, 100])
        tp = traj[traj.policy == name].sort_values("t", ascending=False)
        if oracle:
            ax.plot(orc.t, orc.left * 100, color=INK, lw=1.6, path_effects=halo)
        ax.plot(tp.t, tp.left * 100, color="white", lw=1.8, ls="--")
        ax.set_title(EN_NAMES.get(name, name) if en else ES_NAMES.get(name, name), loc="left", fontsize=10.5)
        ax.set_xlim(30.5, 0.5)
        ax.set_xticks([30, 20, 10, 1])
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("rooms left [%]" if en else "hab. libres [%]")
    for ax in axes[-1, :]:
        ax.set_xlabel("days to arrival" if en else "días para la llegada")
    fig.subplots_adjust(left=0.06, right=0.9, top=0.9, bottom=0.16, wspace=0.08, hspace=0.3)
    cax = fig.add_axes([0.92, 0.15, 0.012, 0.7])
    cb = fig.colorbar(im, cax=cax, ticks=np.arange(50, 501, 50))
    cb.set_label("price charged [USD]" if en else "precio cobrado [USD]")
    fig.suptitle(en_title(preset) if en else TITLES[preset], x=0.06, ha="left", fontsize=12)
    if en:                                       # thesis figure: the caption carries the explanation
        out = REPO / "Report" / "overleaf" / "figures" / f"policy_map_{preset}.png"
        fig.subplots_adjust(bottom=0.1)
        fig.savefig(out, dpi=200)
        plt.close(fig)
        return out
    note = (f"precio mediano cobrado en cada estado alcanzado (200 noches con los mismos clientes, 30 semillas) · "
            f"escala: todo el rango de precios\ngris: estado que la política nunca alcanza (< {MIN_N} decisiones) · "
            f"línea discontinua: habitaciones libres típicas de la política")
    if not rl_only:
        note += " · DLP y ritmo: una corrida (~20 decisiones por celda)"
    if oracle:
        note += " · línea negra: las del oráculo en las mismas noches"
    fig.text(0.06, 0.015, note, fontsize=8, color=MUTED)
    out = FIG / f"politica_observada_{preset}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("presets", nargs="*", default=CELLS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--redraw", action="store_true", help="draw from the saved CSVs, no replay")
    ap.add_argument("--all", action="store_true", help="also draw DLP and the pace rule")
    ap.add_argument("--oracle", action="store_true", help="draw the oracle's rooms-left path on every panel")
    ap.add_argument("--en", action="store_true", help="English labels, written to the thesis figures folder")
    a = ap.parse_args()
    for p in a.presets:
        if a.redraw:
            cells, traj = pd.read_csv(POL / p / "observed.csv"), pd.read_csv(POL / p / "observed_path.csv")
        else:
            cells, traj = observe(p, a.workers)
        print("saved", draw(p, cells, traj, rl_only=not a.all, oracle=a.oracle, en=a.en))
    return 0


if __name__ == "__main__":
    sys.exit(main())
