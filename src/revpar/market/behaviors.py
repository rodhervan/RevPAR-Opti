"""Rule-based competitor behaviors (design doc §7).

Interface: a behavior is constructed per hotel per episode and called once
per period with (own state, public info); it returns a price. The env clips
all prices to [price_min, price_max] afterwards — behaviors may be sloppy.

public info (lagged, i.e. from the previous period):
    {"prices": {hotel_name: price}, "median": float, "min": float}
own state:
    {"capacity": int, "initial_capacity": int, "t": int, "horizon": int,
     "last_price": float, "cum_sales": int}
"""

from __future__ import annotations

import statistics

import numpy as np


class ZIRandom:
    """Zero-intelligence: uniform-random price each period (MARLEM's
    validation agent)."""

    def __init__(self, rng, p_min, p_max):
        self.rng, self.p_min, self.p_max = rng, p_min, p_max

    def price(self, own, public) -> float:  # noqa: ARG002
        return float(self.rng.uniform(self.p_min, self.p_max))


class FixedPrice:
    def __init__(self, rng, p_min, p_max, price=None):  # noqa: ARG002
        self.value = price if price is not None else (p_min + p_max) / 2

    def price(self, own, public) -> float:  # noqa: ARG002
        return float(self.value)


class CostPlus:
    def __init__(self, rng, p_min, p_max, cost=80.0, markup=0.5):  # noqa: ARG002
        self.value = cost * (1.0 + markup)

    def price(self, own, public) -> float:  # noqa: ARG002
        return float(self.value)


class PaceRepricer:
    """Raise price when selling ahead of linear pace, cut when behind.

    Empirical face validity: NYC snapshot data shows hotels discounting
    weak nights into arrival and ramping strong ones (wiki: rate snapshot
    pipeline page).
    """

    def __init__(self, rng, p_min, p_max, delta=0.10, start=None,  # noqa: ARG002
                 curve_profile=None, target_occ=1.0):
        self.delta = delta
        self.p_min, self.p_max = p_min, p_max
        self.current = start if start is not None else (p_min + p_max) / 2
        # Demand v2: the pace target follows the expected BOOKING CURVE (lead-time
        # arrival profile) and a budgeted occupancy, the way a revenue manager
        # compares on-the-books to a forecast. Linear pace to 100 percent (v1)
        # when curve_profile is None and target_occ = 1.
        self.curve_profile, self.target_occ = curve_profile, target_occ
        self._weights = None

    def _expected_share(self, t: int, horizon: int) -> float:
        if self.curve_profile is None:
            return (horizon - t) / horizon
        if self._weights is None:
            from .demand import lead_weights  # noqa: PLC0415  (no import cycle: demand -> config)
            self._weights = lead_weights(self.curve_profile, horizon)
        return sum(w for d, w in self._weights.items() if d > t)

    def price(self, own, public) -> float:  # noqa: ARG002
        elapsed = own["horizon"] - own["t"]
        if elapsed > 0:
            target = own["initial_capacity"] * self.target_occ * self._expected_share(own["t"], own["horizon"])
            if own["cum_sales"] > target:
                self.current *= 1.0 + self.delta
            elif own["cum_sales"] < target:
                self.current *= 1.0 - self.delta
        self.current = float(min(max(self.current, self.p_min), self.p_max))
        return self.current


class Matcher:
    """Lagged market median + offset (BAR-matching chain).
    `adjust` < 1 (pre-registration §29, advisor item O1.1): partial adjustment, the price moves only that share of
    the way from its last value to the target each day (1 = full matching, the default)."""

    def __init__(self, rng, p_min, p_max, offset=0.0, adjust=1.0):  # noqa: ARG002
        self.offset, self.adjust = offset, adjust
        self.fallback = (p_min + p_max) / 2
        self._last = None

    def price(self, own, public) -> float:  # noqa: ARG002
        if not public["prices"]:
            return float(self.fallback)
        others = [p for name, p in public["prices"].items() if name != own["name"]]
        target = float(statistics.median(others) + self.offset) if others else float(self.fallback)
        if self.adjust >= 1.0:
            return target
        self._last = target if self._last is None else self._last + self.adjust * (target - self._last)
        return float(self._last)


class Undercutter:
    """Lagged market minimum − delta."""

    def __init__(self, rng, p_min, p_max, delta=10.0):  # noqa: ARG002
        self.delta = delta
        self.fallback = (p_min + p_max) / 2

    def price(self, own, public) -> float:  # noqa: ARG002
        others = [p for name, p in public["prices"].items() if name != own["name"]]
        return float(min(others) - self.delta) if others else float(self.fallback)


class InformedRMS:
    """A hotel running a revenue-management system fed with MARKET demand data
    (forward-looking demand products that chains buy). It observes the true
    current demand level with multiplicative noise and prices proportionally:
        price = anchor * signal^kappa,  signal = level * exp(noise_sd * eps).
    (Docs write this as h_j = p_bar_j * s_hat^chi_j with EMA weight
    vartheta_j and noise nu_j; the exponent is chi_j there because kappa_i
    is the quality tier.) This is the realistic mechanism by which a rival's price can LEAD the
    learner's own sales as a signal of demand (pre-registration H2).
    """

    def __init__(self, rng, p_min, p_max, anchor=None, kappa=1.0, noise_sd=0.15,
                 smoothing=0.3, curve_profile=None, target_occ=None):
        self.rng = rng
        self.anchor = anchor if anchor is not None else (p_min + p_max) / 2
        self.kappa, self.noise_sd = kappa, noise_sd
        self.smoothing = smoothing        # EMA weight on the newest signal (1 = no smoothing)
        self._signal = None
        # Inventory-aware variant (pre-registration §13, X4 `inv`): the price is also
        # multiplied by the booking pace = (rooms sold + 1) / (expected rooms sold + 1),
        # expected = capacity * target_occ * booking-curve share elapsed (the pace rule's
        # target), clipped to [0.5, 2]. Off when target_occ is None.
        self._pace = (PaceRepricer(rng, p_min, p_max, curve_profile=curve_profile, target_occ=target_occ)
                      if target_occ is not None else None)

    def price(self, own, public) -> float:  # noqa: ARG002
        level = float(own.get("demand_level", 1.0))
        raw = level * float(np.exp(self.noise_sd * self.rng.normal()))
        if self._signal is None or self.smoothing >= 1.0:
            self._signal = raw
        else:
            self._signal = (1.0 - self.smoothing) * self._signal + self.smoothing * raw
        price = self.anchor * self._signal ** self.kappa
        if self._pace is not None:
            expected = (own["initial_capacity"] * self._pace.target_occ
                        * self._pace._expected_share(own["t"], own["horizon"]))
            price *= min(2.0, max(0.5, (own["cum_sales"] + 1.0) / (expected + 1.0)))
        return float(price)


class Shocked:
    """Wraps any registered rule with the idiosyncratic shocks observed in real
    comp sets (data/calibration/nyc_market_moments.json): flash promotions
    (one-period deep discount) and closures (sold out / group block: priced at
    the cap, hence unaffordable). Unpredictable from the learner's own sales,
    so the price tape carries information the pace signal does not.
    """

    def __init__(self, rng, p_min, p_max, base="pace", base_params=None,
                 promo_prob=0.02, promo_depth=0.25, close_prob=0.02, stickiness=0.0):
        self.rng, self.p_max = rng, p_max
        self.base = REGISTRY[base](rng, p_min, p_max, **(base_params or {}))
        self.promo_prob, self.promo_depth, self.close_prob = promo_prob, promo_depth, close_prob
        self.stickiness = stickiness      # menu cost: keep last price unless |change| > this fraction
        self._last = None

    def price(self, own, public) -> float:
        p = float(self.base.price(own, public))
        if self.stickiness > 0 and self._last is not None and self._last < self.p_max:
            if abs(p - self._last) <= self.stickiness * self._last:
                p = self._last
        u = float(self.rng.random())
        if u < self.close_prob:
            self._last = float(self.p_max)
            return self._last
        self._last = p
        if u < self.close_prob + self.promo_prob:
            return p * (1.0 - self.promo_depth)     # one-period promotion, base price kept
        return p


REGISTRY = {
    "zi_random": ZIRandom,
    "fixed": FixedPrice,
    "cost_plus": CostPlus,
    "pace": PaceRepricer,
    "matcher": Matcher,
    "undercutter": Undercutter,
    "informed_rms": InformedRMS,
    "shocked": Shocked,
}


def make_behavior(name: str, rng, p_min: float, p_max: float, params: dict):
    if name not in REGISTRY:
        raise ValueError(f"Unknown behavior '{name}'. Available: {sorted(REGISTRY)}")
    return REGISTRY[name](rng, p_min, p_max, **params)
