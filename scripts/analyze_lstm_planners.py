"""Standalone LSTM forecaster with classical planners (pre-registration §17.4).

On the fixed-customer nights 70000-70199 of the 6 base markets:
  - DLP-LSTM vs fair DLP and SAA-LSTM vs fair SAA: paired by night, bootstrap over nights;
  - §14 lagged PPO (30 seeds) vs each LSTM planner: bootstrap over seeds, then nights;
  - forecast accuracy: RMSE of the log demand level, LSTM vs the fair planners' particle filter.
The forecasts were not stored by planning_eval.py, so --replay replays DLP-LSTM night by night
(deterministic, same prices as in policies.csv) with the fair planners' particle filter run in
the shadow on the same trajectory; both predict the level of the period being priced.
Descriptive, no decision rule (§17.4).
Output: HPC/results/crn_planning/forecast_17_4.csv (--replay), HPC/results/crn_planning/report_17_4.md
Usage : python scripts/analyze_lstm_planners.py --replay [--workers N]   (WSL venv: needs torch)
        python scripts/analyze_lstm_planners.py
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "HPC" / "results"
OUT = RES / "crn_planning"
FCAST = OUT / "forecast_17_4.csv"
CELLS = ["v2_medium_R1_kall", "v2_loose_R1_kall", "v2_tight_R1_kall",
         "v2_medium_R0_kall", "v2_loose_R0_kall", "v2_tight_R0_kall"]
NIGHTS = list(range(70_000, 70_200))
PAIRS = [("DLP-LSTM (justo)", "DLP (justo)"), ("SAA-LSTM (justo)", "SAA (justo)")]
B = 4000


def replay_night(preset: str, night: int) -> pd.DataFrame:
    from revpar.market.config import get_preset
    from revpar.market.env import CompetitiveHotelMarketEnv
    from revpar.market.oracle import _price_to_action
    from revpar.market.planning import DLPLSTM, LevelFilter

    class Probe(DLPLSTM):
        def reset(self, obs, info) -> None:
            super().reset(obs, info)
            self.pf = LevelFilter(self.cfg, self.seed * 1_000_003 + self.night)   # as the fair planners
            self.rec = []

        def act(self, env, obs, info) -> float:
            if self.prev is not None:                                          # same update as _observe
                li = env.learner_idx
                caps_before = [c + s for c, s in zip(env.capacities, env.last_sales)]
                self.pf.update(env.last_prices, caps_before, self.prev, env.mkt.horizon, li, env.last_sales[li])
            p = super().act(env, obs, info)
            self.rec.append((env.t, np.log(max(env.current_level, 0.05)), self.fc.mu,
                             float(np.sum(self.pf.w * np.log(self.pf.level())))))
            return p

    cfg = get_preset(preset, information_regime="lagged")
    cfg = replace(cfg, market=replace(cfg.market, crn=True))
    env = CompetitiveHotelMarketEnv(cfg)
    obs, inf = env.reset(seed=night)
    pol = Probe(cfg, "fair")
    pol.night = night
    pol.reset(obs, inf)
    done, total = False, 0.0
    while not done:
        p = pol.act(env, obs, inf)
        obs, _, done, _, inf = env.step(_price_to_action(env, p))
        total += inf["learner_profit"]
    d = pd.DataFrame(pol.rec, columns=["t", "log_level", "lstm", "filter"])
    d.insert(0, "seed_id", night)
    d.insert(0, "preset", preset)
    d["profit"] = total                       # check: equals DLP-LSTM (justo) in policies.csv
    return d


def replay(workers: int) -> int:
    done = set()
    if FCAST.exists():
        d = pd.read_csv(FCAST, usecols=["preset", "seed_id"])
        done = set(zip(d.preset, d.seed_id))
    tasks = [(p, n) for p in CELLS for n in NIGHTS if (p, n) not in done]
    print(f"{len(tasks)} night(s) to replay with {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, fut in enumerate(as_completed([ex.submit(replay_night, *t) for t in tasks]), 1):
            fut.result().to_csv(FCAST, mode="a", header=not FCAST.exists(), index=False)
            if k % 100 == 0:
                print(f"  {k}/{len(tasks)}", flush=True)
    print("=== done ===")
    return 0


def ci(x: np.ndarray) -> str:
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"{x.mean():+.2%} [{lo:+.2%}, {hi:+.2%}]"


def report() -> int:
    rng = np.random.default_rng(174)
    out = ["# Standalone LSTM forecaster with classical planners (pre-registration §17.4)", "",
           "Fixed-customer nights 70000-70199. Differences are relative profit per night. "
           "LSTM planner vs its filter-based counterpart: paired bootstrap over nights. "
           "PPO (§14 lagged, 30 seeds) vs planner: bootstrap over seeds, then nights. Descriptive, no decision rule.", "",
           "## Profit", "",
           "| market | DLP-LSTM vs fair DLP | SAA-LSTM vs fair SAA | PPO vs DLP-LSTM | PPO vs SAA-LSTM | PPO vs fair SAA |",
           "|---|---|---|---|---|---|"]
    for p in CELLS:
        pl = pd.read_csv(OUT / p / "policies.csv", usecols=["policy", "seed_id", "profit"])
        pl = pl[pl.seed_id.isin(NIGHTS)].pivot_table(index="seed_id", columns="policy", values="profit")
        ag = pd.read_csv(RES / "crn" / p / "policies.csv", usecols=["policy", "regime", "seed", "seed_id", "profit"])
        ag = ag[(ag.policy == "PPO") & (ag.regime == "lagged") & ag.seed_id.isin(NIGHTS)]
        ppo = ag.pivot_table(index="seed", columns="seed_id", values="profit")[pl.index].to_numpy()  # seeds x nights
        n_s, n_n = ppo.shape
        idx = rng.integers(0, n_n, (B, n_n))
        si = rng.integers(0, n_s, (B, n_s))
        ppo_b = np.array([ppo[s][:, i].mean() for s, i in zip(si, idx)])
        cells = []
        for a, b in PAIRS:
            x, y = pl[a].to_numpy(), pl[b].to_numpy()
            cells.append(ci(x[idx].mean(1) / y[idx].mean(1) - 1))
        for name in ["DLP-LSTM (justo)", "SAA-LSTM (justo)", "SAA (justo)"]:
            cells.append(ci(ppo_b / pl[name].to_numpy()[idx].mean(1) - 1))
        out.append(f"| {p} ({n_s} seeds) | " + " | ".join(cells) + " |")

    if FCAST.exists():
        fc = pd.read_csv(FCAST)
        out += ["", "## Forecast accuracy (RMSE of the log demand level of the period being priced)", "",
                "Same trajectory for both (the DLP-LSTM prices). Interval: bootstrap over nights of the "
                "RMSE difference LSTM minus filter.", "",
                "| market | nights | LSTM | particle filter | LSTM - filter [95% CI] | DLP-LSTM profit replayed exactly |",
                "|---|---|---|---|---|---|"]
        for p in CELLS:
            d = fc[fc.preset == p]
            if d.empty:
                continue
            g = d.assign(el=(d.lstm - d.log_level) ** 2, ef=(d["filter"] - d.log_level) ** 2).groupby("seed_id")
            se = g[["el", "ef"]].sum().to_numpy()
            cnt = g.size().to_numpy()
            ib = rng.integers(0, len(cnt), (B, len(cnt)))
            diff = np.sqrt(se[ib, 0].sum(1) / cnt[ib].sum(1)) - np.sqrt(se[ib, 1].sum(1) / cnt[ib].sum(1))
            rl, rf = np.sqrt(se[:, 0].sum() / cnt.sum()), np.sqrt(se[:, 1].sum() / cnt.sum())
            lo, hi = np.percentile(diff, [2.5, 97.5])
            pl = pd.read_csv(OUT / p / "policies.csv").query("policy == 'DLP-LSTM (justo)'").set_index("seed_id").profit
            prof = g.profit.first()
            exact = np.isclose(prof, pl.reindex(prof.index), rtol=1e-9).mean()
            out.append(f"| {p} | {len(cnt)} | {rl:.3f} | {rf:.3f} | {rl - rf:+.3f} [{lo:+.3f}, {hi:+.3f}] | {exact:.0%} |")
    path = OUT / "report_17_4.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    return replay(args.workers) if args.replay else report()


if __name__ == "__main__":
    sys.exit(main())
