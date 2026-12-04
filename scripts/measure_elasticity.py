"""Implied price elasticities of a market preset (assumption A3; pre-registration §13 X2).

At equal prices and unconstrained capacity the model's demand has a closed form, so the
elasticities are computed exactly (arc, +5% at 275):
  market   all hotels move together: S(p) = sum_lead w(lead) * P(WTP_lead >= p)
  own      one hotel moves, rivals stay: its sales = sum_lead w(lead) * P(WTP_lead >= p_own)
           * logit share among the affordable hotels kept by the consideration set
           (with k = 3 and four hotels, a hotel above three equal rivals is never considered)
`sales()` keeps the simulation version (fixed-price rivals, 400 nights); with wide WTP
dispersion its noise is about +-0.2, because random-number streams desynchronise across
prices, so it is a cross-check only.

Usage: python scripts/measure_elasticity.py [preset ...]
"""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
from scipy.stats import norm

from revpar.market.config import HotelConfig, get_preset
from revpar.market.demand import lead_label, lead_weights
from revpar.market.env import CompetitiveHotelMarketEnv
from revpar.market.oracle import _price_to_action

P, STEP = 275.0, 1.05


def _survival(cfg, p: float) -> np.ndarray:
    """P(WTP >= p) per lead day 1..T and the arrival weights of those days."""
    d, T = cfg.demand, cfg.market.horizon
    w = lead_weights(d.arrival_profile, T)
    leads = np.arange(1, T + 1)
    sf = []
    for lead in leads:
        kind, med, sig = d.wtp_by_lead[lead_label(int(lead))]
        assert kind == "lognormal"
        sf.append(norm.sf(np.log(p / med) / sig))
    return np.array([w.get(int(x), 0.0) for x in leads]), np.array(sf)


def analytic(cfg, p: float = P, step: float = STEP) -> tuple[float, float]:
    """(own-price, market) arc elasticities at a common price p."""
    w, sf0 = _survival(cfg, p)
    _, sf1 = _survival(cfg, step * p)
    market = np.log((w * sf1).sum() / (w * sf0).sum()) / np.log(step)
    n = len(cfg.hotels)
    k, beta = cfg.demand.consideration_k, cfg.demand.logit_beta_price
    if k is not None and k < n:
        share1 = 0.0                       # the most expensive of n affordable hotels is dropped
    else:
        share1 = np.exp(-beta * step * p) / (np.exp(-beta * step * p) + (n - 1) * np.exp(-beta * p))
    own0 = (w * sf0).sum() / n
    own1 = (w * sf1).sum() * share1
    own = np.log(own1 / own0) / np.log(step) if own1 > 0 else -np.inf
    return float(own), float(market)


def sales(preset, p_own, p_riv, seeds):
    """Simulation cross-check: learner and fixed-price rivals, unconstrained capacity."""
    cfg = get_preset(preset, information_regime="blind")
    hotels = [replace(h, capacity=10_000) if h.behavior == "learner" else
              HotelConfig(h.name, capacity=10_000, unit_cost=h.unit_cost, behavior="fixed",
                          behavior_params={"price": p_riv})
              for h in cfg.hotels]
    cfg = replace(cfg, hotels=hotels)
    tot_own = tot_all = 0
    for s in seeds:
        env = CompetitiveHotelMarketEnv(cfg)
        env.reset(seed=s)
        done = False
        while not done:
            _, _, t, tr, info = env.step(_price_to_action(env, p_own))
            done = t or tr
        tot_own += env.cum_sales[env.learner_idx]
        tot_all += sum(env.cum_sales)
    return tot_own, tot_all


def main() -> None:
    for preset in (sys.argv[1:] or ["v2_medium_R1", "v2_medium_R1_kall", "v2_medium_R1_beta05"]):
        own, mkt = analytic(get_preset(preset))
        print(f"{preset:22s} own-price elasticity {own:6.2f}   market elasticity {mkt:6.2f}")


if __name__ == "__main__":
    main()
