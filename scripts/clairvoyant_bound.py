"""Upper bound on the perfect-information optimum of each test night (pre-registration §29, "Upper bound on the
perfect-information optimum", 2026-12-01; advisor O5.3).

Relaxation: no rivals, and the hotel may refuse customers. In fixed-customer mode the customers of each day and their
willingness to pay are independent of prices, and in the market the hotel sells on a day only to customers whose
willingness to pay covers its price, never more than its rooms. The relaxed optimum, an exact dynamic program over
days and rooms left, is therefore at least the profit of any price path on that night.
Usage : python scripts/clairvoyant_bound.py [--nights 200]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from revpar.market.clairvoyant import _action, crn_config  # noqa: E402
from revpar.market.config import get_preset  # noqa: E402
from revpar.market.demand import draw_arrivals, draw_wtp  # noqa: E402
from revpar.market.env import CompetitiveHotelMarketEnv  # noqa: E402

PRESETS = [f"v2_{c}_{r}_kall" for r in ("R1", "R0") for c in ("tight", "medium", "loose")]
CRN = REPO / "HPC" / "results" / "crn"
OUT = REPO / "data" / "results" / "clairvoyant_bound.csv"


def customers(env: CompetitiveHotelMarketEnv, seed: int) -> list[np.ndarray]:
    """Willingness to pay of the customers of each day (first day first), drawn exactly as the simulator draws them.
    The demand level is advanced here, not by stepping, so no price path is involved."""
    env.reset(seed=seed)
    dem, T = env.cfg.demand, env.mkt.horizon
    li = env.learner_idx
    scale = 1.0 + dem.tier_wtp_scaling * env.tiers[li]
    level, x, out = env.episode_multiplier, 0.0, []
    for t in range(T, 0, -1):
        rng = np.random.default_rng([env._crn_base, 2, t])
        k = draw_arrivals(dem, rng, level, t, T)
        out.append(scale * np.array([draw_wtp(dem, rng, t) for _ in range(k)]))
        if dem.level_ar1 is not None:
            rho, sigma = dem.level_ar1
            x = rho * x + sigma * float(env._level_rng.normal())
            level = max(0.05, env.episode_multiplier * float(np.exp(x)))
    return out


def bound(days: list[np.ndarray], cap: int, cost: float, pmin: float, pmax: float) -> float:
    """max over prices and accepted customers: sum_t j_t (p_t - cost), j_t <= #{w >= p_t}, sum_t j_t <= cap."""
    V = np.zeros(cap + 1)                      # V[c] = best profit of the remaining days with c rooms left
    for w in reversed(days):
        w = np.sort(w[w >= pmin])[::-1][:cap]
        r = np.concatenate([[0.0], np.arange(1, len(w) + 1) * (np.minimum(w, pmax) - cost)])   # r[j], sell j today
        new = V.copy()
        for j in range(1, len(r)):
            new[j:] = np.maximum(new[j:], r[j] + V[: cap + 1 - j])
        V = new
    return float(V[cap])


def check_arrivals(env, seed: int, path: list[float], days: list[np.ndarray]) -> None:
    """The simulator's arrivals per day (sales + lost) on a stored path equal the extracted customers."""
    env.reset(seed=seed)
    for t, p in enumerate(path):
        _, _, term, trunc, info = env.step(_action(env, p))
        assert sum(info["sales"].values()) + info["lost_customers"] == len(days[t]), (seed, t)
        if term or trunc:
            break


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=200)
    args = ap.parse_args()
    summ = pd.read_csv(CRN / "summary.csv")
    rows = []
    for preset in PRESETS:
        cfg = crn_config(get_preset(preset))
        env = CompetitiveHotelMarketEnv(cfg)
        li = env.learner_idx
        cap, cost = env.hotels[li].capacity, env.hotels[li].unit_cost
        ora = pd.read_csv(CRN / preset / "oracle.csv").set_index("seed_id")
        for seed in list(ora.index)[: args.nights]:
            days = customers(env, int(seed))
            if seed < ora.index[0] + 5:
                check_arrivals(env, int(seed), json.loads(ora.loc[seed, "path"]), days)
            u = bound(days, cap, cost, env.mkt.price_min, env.mkt.price_max)
            ref = float(ora.loc[seed, "profit"])
            assert u >= ref - 1e-6, (preset, seed, u, ref)
            rows.append({"preset": preset, "seed_id": int(seed), "customers": int(sum(len(d) for d in days)),
                         "bound": u, "reference": ref})
        d = pd.DataFrame([r for r in rows if r["preset"] == preset])
        agent = float(summ[(summ.preset == preset) & (summ.policy == "PPO") & (summ.regime == "lagged")]["mean"].iloc[0])
        print(f"{preset:20s} nights {len(d):3d}  customers {d.customers.mean():5.0f}  bound {d.bound.mean():8.0f}  "
              f"reference {d.reference.mean():8.0f} ({100 * d.reference.mean() / d.bound.mean():.1f}% of bound)  "
              f"lagged PPO {agent:8.0f} ({100 * agent / d.bound.mean():.1f}% of bound, "
              f"{100 * agent / d.reference.mean():.1f}% of reference)", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("saved", OUT.relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
