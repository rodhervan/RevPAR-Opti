"""Calibrated demand model — THE single demand curve for simulators and models.

Transfer-and-rescale composition (see wiki/synthesis/data_strategy.md):

- SHAPES (transferable, from the 119k bookings — wiki/synthesis/demand_calibration.md):
  price elasticity, lead-time arrival profile, cancellation hazard,
  day-of-week multipliers.
- SCALE (market-specific, NYC): reference price = 2025 NYC ADR anchor
  ($333.71, CoStar/OSC); base demand volume pinned so expected occupancy at
  the reference price matches the 2025 NYC anchor (84.1%).

Price response is constant-elasticity (power law), matching the project's
concept page (wiki/concepts/price_elasticity.md):

    D(p) = D_base * (p / p_ref)^elasticity

Baseline elasticity -0.4 (within-stay-night estimate -0.383); experiments
must sweep [-0.4, -2.0] per the calibration page.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Calibrated shape constants — estimated 2026-08-21 by scripts/calibrate_demand.py
# on Antonio et al. (2019). Source of record: data/calibration/demand_parameters.json
# (embedded here so simulators are self-contained in RLlib workers).
# ---------------------------------------------------------------------------

# (lead_lo, lead_hi_inclusive, booking_share, cancel_prob)
LEAD_BUCKETS: tuple[tuple[int, int, float, float], ...] = (
    (0, 1, 0.0771, 0.0762),
    (2, 3, 0.0318, 0.1029),
    (4, 7, 0.0496, 0.1252),
    (8, 14, 0.0586, 0.2221),
    (15, 30, 0.1002, 0.3160),
    (31, 60, 0.1432, 0.3661),
    (61, 90, 0.1063, 0.3967),
    (91, 400, 0.4331, 0.5082),
)

DOW_DEMAND_MULT = {  # Portuguese bookings, mean 1 (see calibration page caveat)
    "Monday": 1.069, "Tuesday": 0.817, "Wednesday": 0.935, "Thursday": 1.123,
    "Friday": 1.155, "Saturday": 1.064, "Sunday": 0.837,
}

# NYC anchors (wiki/sources/nyc_market_data.md)
NYC_REF_PRICE = 333.71       # 2025 NYC ADR, CoStar/OSC
NYC_TARGET_OCCUPANCY = 0.841  # 2025 NYC occupancy

BASELINE_ELASTICITY = -0.4    # sweep [-0.4, -2.0] in experiments


def _bucket(lead: int) -> tuple[int, int, float, float]:
    for b in LEAD_BUCKETS:
        if b[0] <= lead <= b[1]:
            return b
    return LEAD_BUCKETS[-1]


@dataclass(frozen=True)
class CalibratedDemand:
    """Expected-demand model over a booking horizon for one stay night.

    `daily_weight(lead)` spreads each bucket's booking share uniformly over
    its days, so the arrival profile integrates to the bucket shares. The
    absolute scale is set by `base_scale`, pinned in __post_init__ so that
    expected NET sales at the reference price equal
    target_occupancy * capacity (capacity truncation ignored in the pin;
    validated by simulation in scripts/validate_simulator.py).
    """

    capacity: int = 100
    horizon: int = 60                      # days before stay; lead runs horizon..1
    elasticity: float = BASELINE_ELASTICITY
    ref_price: float = NYC_REF_PRICE
    target_occupancy: float = NYC_TARGET_OCCUPANCY
    cancellations: bool = True
    base_scale: float = field(default=0.0)  # 0 -> pinned automatically

    def __post_init__(self):
        if self.elasticity >= 0:
            raise ValueError("elasticity must be negative")
        if self.base_scale == 0.0:
            denom = sum(
                self.daily_weight(t) * self.survival(t)
                for t in range(1, self.horizon + 1)
            )
            object.__setattr__(
                self, "base_scale",
                self.target_occupancy * self.capacity / denom,
            )

    def daily_weight(self, lead: int) -> float:
        lo, hi, share, _ = _bucket(lead)
        return share / (hi - lo + 1)

    def cancel_prob(self, lead: int) -> float:
        return _bucket(lead)[3] if self.cancellations else 0.0

    def survival(self, lead: int) -> float:
        return 1.0 - self.cancel_prob(lead)

    def price_factor(self, price: float) -> float:
        return (max(price, 1e-6) / self.ref_price) ** self.elasticity

    def expected_gross(self, price: float, lead: int, multiplier: float = 1.0) -> float:
        """Expected bookings at this lead for this price (before cancellations)."""
        return self.base_scale * self.daily_weight(lead) * multiplier * self.price_factor(price)

    def expected_net(self, price: float, lead: int, multiplier: float = 1.0) -> float:
        return self.expected_gross(price, lead, multiplier) * self.survival(lead)

    # -- convenience for LP/stochastic models: demand matrix on a price grid --
    def net_demand_matrix(self, price_grid: np.ndarray, multiplier: float = 1.0) -> np.ndarray:
        """Expected net demand, shape (horizon, len(price_grid)); row 0 = lead=horizon."""
        leads = np.arange(self.horizon, 0, -1)
        w = np.array([self.daily_weight(t) * self.survival(t) for t in leads])
        pf = np.array([self.price_factor(p) for p in price_grid])
        return self.base_scale * multiplier * np.outer(w, pf)


def dow_multiplier(day_name: str) -> float:
    return DOW_DEMAND_MULT[day_name]


def load_params_json(path: str | Path) -> dict:
    """Load data/calibration/demand_parameters.json (source of record)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
