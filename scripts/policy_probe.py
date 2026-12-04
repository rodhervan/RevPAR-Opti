"""What the learned policy is (advisor, 2026-10-24): query trained PPO agents directly.

For each market and agent family (§14 PPO = "no tune", §16.1 tuned PPO = "tune"), using the best
checkpoints of all 30 seeds:
  1. typical states: the agent (seed 0) plays the 200 fixed-customer test nights; the median of
     every observation feature at each day to arrival is recorded;
  2. policy map: price for every (days to arrival x share of rooms left), other features at
     their typical value for that day; median over the 30 seeds;
  3. reaction to rivals: price as yesterday's rival prices move together from $100 to $450, at
     20 and 7 days to arrival with the typical share of rooms left;
  4. decision data: every (observation, price) the tuned agents choose on the test nights, for a
     distilled decision tree (scripts/policy_report.py).
Outputs: HPC/results/policy/<preset>/{typical,map,rivals,decisions}.csv
Usage (WSL, rl_env): python scripts/policy_probe.py --ckpt <dir with hpc30/ and ppo/> [--presets ...]
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from revpar.market.benchmark import MarketRLPolicy
from revpar.market.config import get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.oracle import _price_to_action

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "HPC" / "results" / "policy"
NIGHTS = [70_000 + i for i in range(200)]
FAMILIES = {"hpc30": "PPO no tune", "ppo": "PPO tune"}


def policies(root: Path, preset: str) -> list[MarketRLPolicy]:
    pat = re.compile(rf"^{re.escape(preset)}_lagged(?:_s(\d+))?$")
    dirs = sorted((d for d in root.iterdir() if pat.match(d.name)), key=lambda d: int(pat.match(d.name).group(1) or 0))
    return [MarketRLPolicy(str(d / "best")) for d in dirs]


def crn_cfg(preset: str):
    c = get_preset(preset, information_regime="lagged")
    return replace(c, market=replace(c.market, crn=True))


def play(cfg, pol, nights, record=None):
    rows = []
    for n in nights:
        env = CompetitiveHotelMarketEnv(cfg)
        obs, info = env.reset(seed=n)
        pol.reset(obs, info)
        done = False
        while not done:
            p = float(pol.act(env, obs, info))
            rows.append({"seed_id": n, "t": env.t, **{f"f{i}": float(v) for i, v in enumerate(obs)}, "price": p})
            obs, _, done, _, info = env.step(_price_to_action(env, p))
    return pd.DataFrame(rows)


def price_of(pol, env, obs) -> float:
    pol.reset(obs, {})
    return float(pol.act(env, obs, {}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--presets", nargs="+", default=["v2_medium_R1_kall", "v2_loose_R0_kall"])
    a = ap.parse_args()
    for preset in a.presets:
        out = OUT / preset
        out.mkdir(parents=True, exist_ok=True)
        cfg = crn_cfg(preset)
        env = CompetitiveHotelMarketEnv(cfg)
        env.reset(seed=NIGHTS[0])
        H = cfg.market.horizon
        maps, rivals, typical_all, decisions = [], [], [], []
        for fam, label in FAMILIES.items():
            pols = policies(Path(a.ckpt) / fam, preset)
            print(f"{preset} {label}: {len(pols)} seeds", flush=True)
            traj = play(cfg, pols[0], NIGHTS)
            feat = [c for c in traj.columns if c.startswith("f")]
            typ = traj.groupby("t")[feat].median()
            typical_all.append(typ.assign(family=label).reset_index())
            # 2. policy map
            caps = np.linspace(0.05, 1.0, 20)
            for t in range(H, 0, -1):
                base = typ.loc[t].to_numpy(dtype=np.float32) if t in typ.index else typ.iloc[-1].to_numpy(dtype=np.float32)
                for cf in caps:
                    o = base.copy()
                    o[0], o[1] = t / H, cf
                    env.t = t
                    ps = [price_of(p, env, o) for p in pols]
                    maps.append({"family": label, "t": t, "cap_frac": cf, "price": float(np.median(ps))})
            # 3. reaction to rivals (all rival prices and their median move together)
            lo, hi = cfg.market.price_min, cfg.market.price_max
            n_riv = len(feat) - 4 - env.window + 1 - 1      # obs = t, cap, last price, sales window, rivals, median
            for t in (20, 7):
                base = typ.loc[t].to_numpy(dtype=np.float32)
                for pr in np.arange(100, 451, 25):
                    o = base.copy()
                    v = (pr - lo) / (hi - lo)
                    o[3 + env.window: 3 + env.window + n_riv] = v
                    o[-1] = v
                    env.t = t
                    ps = [price_of(p, env, o) for p in pols]
                    rivals.append({"family": label, "t": t, "rival_price": pr, "price": float(np.median(ps)),
                                   "p25": float(np.quantile(ps, 0.25)), "p75": float(np.quantile(ps, 0.75))})
            # 4. decisions of every seed (tree data), tuned agents only
            if fam == "ppo":
                for k, p in enumerate(pols):
                    decisions.append(play(cfg, p, NIGHTS).assign(seed=k))
        pd.concat(typical_all).to_csv(out / "typical.csv", index=False)
        pd.DataFrame(maps).to_csv(out / "map.csv", index=False)
        pd.DataFrame(rivals).to_csv(out / "rivals.csv", index=False)
        pd.concat(decisions).to_csv(out / "decisions.csv", index=False)
        print(f"saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
