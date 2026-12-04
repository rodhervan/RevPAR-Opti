"""X2 rules-only check against Enz (2004, 2009) (pre-registration §13).

Enz et al.: hotels priced above their competitive set have lower relative occupancy
but higher relative RevPAR. Here the learner slot posts 10% above the rivals' previous-day
median price (a premium policy that reads a daily rate shopper); the rivals follow their
rules. Index = learner's occupancy (RevPAR) / mean of the rivals' occupancy (RevPAR) on the
same nights. The pattern holds if occupancy index < 1 and RevPAR index > 1.

Output: data/results/enz_check.md
Usage : python scripts/enz_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from revpar.market.config import get_preset
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.oracle import _price_to_action

RES = Path(__file__).resolve().parents[1] / "data" / "results"
PRESETS = ["v2_medium_R1", "v2_medium_R1_kall", "v2_medium_R1_x2",
           "v2_medium_R0", "v2_medium_R0_kall", "v2_medium_R0_x2"]


def indices(preset: str, premium: float, nights: list[int]) -> tuple[float, float]:
    cfg = get_preset(preset, information_regime="lagged")
    occ_i, revpar_i = [], []
    for n in nights:
        env = CompetitiveHotelMarketEnv(cfg)
        env.reset(seed=n)
        done = False
        while not done:
            li = env.learner_idx
            rivals = [p for i, p in enumerate(env.last_prices) if i != li]
            env_price = premium * float(np.median(rivals))
            _, _, t, tr, _ = env.step(_price_to_action(env, env_price))
            done = t or tr
        k = env.episode_kpis()["hotels"]
        me = k["learner"]
        others = [v for h, v in k.items() if h != "learner"]
        occ_i.append(me["occupancy"] / np.mean([o["occupancy"] for o in others]))
        revpar_i.append(me["revpar"] / np.mean([o["revpar"] for o in others]))
    return float(np.mean(occ_i)), float(np.mean(revpar_i))


def main() -> int:
    nights = [70_000 + i for i in range(200)]
    md = ["# Enz check: learner 10% above the rivals' previous-day median (rules-only, 200 nights)", "",
          "| market | occupancy index | RevPAR index | Enz pattern (occ < 1, RevPAR > 1) |", "|---|---|---|---|"]
    for p in PRESETS:
        o, r = indices(p, 1.10, nights)
        md.append(f"| {p} | {o:.3f} | {r:.3f} | {'yes' if o < 1 < r else 'no'} |")
        print(md[-1], flush=True)
    (RES / "enz_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
