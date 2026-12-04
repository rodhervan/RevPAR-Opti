"""Customer arrival, willingness-to-pay, and choice models (design doc §4).

Allocation is per-customer and sequential within a period: each arriving
customer draws a WTP, considers hotels with inventory, and chooses per the
configured model. Capacity depletes as customers book, so within-period
sell-outs are handled naturally.
"""

from __future__ import annotations

from functools import lru_cache

from .config import DemandConfig, sample, spec_mean

# Lead-time buckets shared with the calibration outputs (wtp_by_lead.json,
# demand_parameters.json lead_time_profile). The market env's `t` is the lead:
# days before arrival (T ... 1). In the docs' book notation the epoch runs
# forward and the lead is ell(t) = T - t + 1; lead_weights below is omega(ell),
# the WTP bucket is b(ell), and the arrival count is
# M_t = max(0, round(m_t * M0 * T * omega(ell))).
LEAD_BUCKET_EDGES = [(0, 1), (2, 3), (4, 7), (8, 14), (15, 30), (31, 60), (61, 90), (91, 10_000)]
LEAD_BUCKET_LABELS = ["0-1", "2-3", "4-7", "8-14", "15-30", "31-60", "61-90", "90+"]


def lead_label(lead: int) -> str:
    for (lo, hi), lab in zip(LEAD_BUCKET_EDGES, LEAD_BUCKET_LABELS):
        if lo <= lead <= hi:
            return lab
    return "90+"


@lru_cache(maxsize=64)
def _lead_weights(profile_items: tuple, horizon: int) -> dict:
    """Per-day arrival weights over leads 1..horizon: bucket share spread
    uniformly over the bucket's days, truncated to the horizon and renormalized.
    Mass beyond the horizon (e.g. the 90+ bucket for T=30) is dropped, so the
    profile describes the SHAPE within the booking window; the level is set by
    cfg.arrivals."""
    profile = dict(profile_items)
    raw = {}
    for (lo, hi), lab in zip(LEAD_BUCKET_EDGES, LEAD_BUCKET_LABELS):
        share = profile.get(lab, 0.0)
        for d in range(max(lo, 1), min(hi, horizon) + 1):
            raw[d] = share / (hi - lo + 1)
    total = sum(raw.get(d, 0.0) for d in range(1, horizon + 1)) or 1.0
    return {d: raw.get(d, 0.0) / total for d in range(1, horizon + 1)}


def lead_weights(profile: dict, horizon: int) -> dict:
    return _lead_weights(tuple(sorted(profile.items())), horizon)


def draw_arrivals(cfg: DemandConfig, rng, multiplier: float = 1.0,
                  lead: int | None = None, horizon: int | None = None) -> int:
    """Base arrival draw scaled by the demand level. With an arrival profile
    the base is redistributed across the horizon by lead-time weight (expected
    total over the episode = horizon * E[base], as without a profile)."""
    if cfg.arrival_dispersion is not None:          # §29: negative binomial with var = phi x mean
        mean = multiplier * spec_mean(cfg.arrivals)
        if cfg.arrival_profile is not None and lead is not None and horizon:
            mean = mean * horizon * lead_weights(cfg.arrival_profile, horizon).get(lead, 0.0)
        if mean <= 0:
            return 0
        phi = cfg.arrival_dispersion
        lam = rng.gamma(mean / (phi - 1.0), phi - 1.0) if phi > 1.0 else mean
        return int(rng.poisson(lam))
    base = sample(cfg.arrivals, rng)
    if cfg.arrival_profile is not None and lead is not None and horizon:
        base = base * horizon * lead_weights(cfg.arrival_profile, horizon).get(lead, 0.0)
    return max(0, round(multiplier * base))


def draw_wtp(cfg: DemandConfig, rng, lead: int | None = None) -> float:
    if cfg.wtp_by_lead is not None and lead is not None:
        spec = cfg.wtp_by_lead.get(lead_label(lead))
        if spec is not None:
            return sample(spec, rng)
    return sample(cfg.wtp, rng)


def _affordable(prices, capacities, w, tiers, gamma):
    """Hotels with inventory whose price is within the customer's WTP
    (tier-scaled: a customer values tier-q at w*(1+γq))."""
    out = []
    for i, p in enumerate(prices):
        if capacities[i] > 0 and p <= w * (1.0 + gamma * tiers[i]):
            out.append(i)
    return out


def choose(cfg: DemandConfig, prices, capacities, tiers, w, rng) -> int | None:
    """Return chosen hotel index, or None (customer lost / outside option)."""
    feasible = _affordable(prices, capacities, w, tiers, cfg.tier_wtp_scaling)
    if not feasible:
        return None
    if cfg.consideration_k is not None and len(feasible) > cfg.consideration_k:
        feasible = sorted(feasible, key=lambda i: prices[i])[: cfg.consideration_k]

    if cfg.choice_model == "cheapest":
        best = min(prices[i] for i in feasible)
        ties = [i for i in feasible if prices[i] == best]
        return int(ties[int(rng.integers(0, len(ties)))]) if len(ties) > 1 else int(ties[0])

    if cfg.choice_model == "logit":
        # MNL over affordable hotels: U_i = βq·tier_i − βp·price_i + Gumbel
        utils = [
            cfg.logit_beta_quality * tiers[i] - cfg.logit_beta_price * prices[i]
            + float(rng.gumbel())
            for i in feasible
        ]
        return int(feasible[int(max(range(len(utils)), key=lambda j: utils[j]))])

    if callable(cfg.choice_model):
        return cfg.choice_model(prices, tiers, capacities, w, rng)

    raise ValueError(f"Unknown choice model: {cfg.choice_model!r}")


def allocate_period_crn(cfg: DemandConfig, prices, capacities, tiers, rng,
                        multiplier: float = 1.0, lead: int | None = None,
                        horizon: int | None = None):
    """Fixed-customer variant of allocate_period (MarketConfig.crn, pre-registration §15).

    The period's arrivals, every customer's WTP and every customer's choice noise (one
    Gumbel per hotel, drawn whether or not the hotel is affordable) are drawn in a fixed
    order and amount that do not depend on prices or capacities. With a period-specific
    `rng`, the customers of a night are therefore identical under any price path, so
    policies can be compared, and a clairvoyant planner run, on exactly the same customers.
    Same distributions as allocate_period; only the order of draws differs."""
    n = len(prices)
    k = draw_arrivals(cfg, rng, multiplier, lead, horizon)
    caps = list(capacities)
    sales = [0] * n
    lost = 0
    surplus = 0.0
    if k == 0:
        return sales, lost, surplus
    wtp = [draw_wtp(cfg, rng, lead) for _ in range(k)]
    noise = rng.gumbel(size=(k, n))
    for c in range(k):
        w = wtp[c]
        feasible = _affordable(prices, caps, w, tiers, cfg.tier_wtp_scaling)
        if not feasible:
            lost += 1
            continue
        if cfg.consideration_k is not None and len(feasible) > cfg.consideration_k:
            feasible = sorted(feasible, key=lambda i: prices[i])[: cfg.consideration_k]
        if cfg.choice_model == "cheapest":
            best = min(prices[i] for i in feasible)
            pick = max((i for i in feasible if prices[i] == best), key=lambda i: noise[c, i])
        elif cfg.choice_model == "logit":
            pick = max(feasible, key=lambda i: cfg.logit_beta_quality * tiers[i]
                       - cfg.logit_beta_price * prices[i] + noise[c, i])
        else:
            raise ValueError("crn mode supports the 'logit' and 'cheapest' choice models")
        sales[pick] += 1
        caps[pick] -= 1
        surplus += max(0.0, w - prices[pick])
    return sales, lost, surplus


def allocate_period(cfg: DemandConfig, prices, capacities, tiers, rng,
                    multiplier: float = 1.0, lead: int | None = None,
                    horizon: int | None = None):
    """Run one period's arrivals. Mutates nothing; returns
    (sales per hotel, lost customers, consumer surplus)."""
    n = len(prices)
    caps = list(capacities)
    sales = [0] * n
    lost = 0
    surplus = 0.0
    for _ in range(draw_arrivals(cfg, rng, multiplier, lead, horizon)):
        w = draw_wtp(cfg, rng, lead)
        pick = choose(cfg, prices, caps, tiers, w, rng)
        if pick is None:
            lost += 1
            continue
        sales[pick] += 1
        caps[pick] -= 1
        surplus += max(0.0, w - prices[pick])
    return sales, lost, surplus
