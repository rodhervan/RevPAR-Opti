"""Tests for demand calibration on synthetic bookings with known properties."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from revpar.demand.calibration import (
    LEAD_LABELS,
    cancellation_hazard,
    estimate_elasticity_within,
    lead_time_profile,
    load_bookings,
    seasonality,
)


def synthetic_bookings(tmp_path, elasticity=-1.0, n_nights=300, seed=7):
    """Bookings CSV where within-night demand responds to price with a
    known elasticity: bookings_bucket = round(base * (p/p0)^elasticity)."""
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.date_range("2015-07-01", periods=n_nights, freq="D")
    lead_mids = {"0-1": 1, "2-3": 2, "4-7": 5, "8-14": 10,
                 "15-30": 20, "31-60": 45, "61-90": 75, "90+": 120}
    for hotel in ["City Hotel", "Resort Hotel"]:
        for d in dates:
            night_level = rng.uniform(5, 15)
            for label, lead in lead_mids.items():
                price = rng.uniform(80, 220)
                n = max(1, round(night_level * (price / 150.0) ** elasticity))
                for _ in range(n):
                    rows.append({
                        "hotel": hotel,
                        "is_canceled": int(rng.random() < min(0.05 + lead / 200, 0.9)),
                        "lead_time": lead,
                        "arrival_date_year": d.year,
                        "arrival_date_month": d.strftime("%B"),
                        "arrival_date_day_of_month": d.day,
                        "deposit_type": "No Deposit",
                        "adr": price,
                    })
    path = tmp_path / "bookings.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def df(tmp_path_factory):
    path = synthetic_bookings(tmp_path_factory.mktemp("cal"))
    return load_bookings(path)


def test_load_drops_bad_adr(tmp_path):
    path = synthetic_bookings(tmp_path, n_nights=5)
    raw = pd.read_csv(path)
    raw.loc[0, "adr"] = -5
    raw.loc[1, "adr"] = 5400
    raw.to_csv(path, index=False)
    d = load_bookings(path)
    assert d.attrs["n_clean"] == d.attrs["n_raw"] - 2
    assert (d["adr"] > 0).all() and (d["adr"] < 1000).all()


def test_within_elasticity_recovers_sign_and_magnitude(df):
    res = estimate_elasticity_within(df)
    assert res["elasticity"] < -0.5, "should recover a clearly negative elasticity"
    assert abs(res["elasticity"] - (-1.0)) < 0.35, "should be near the true -1.0"


def test_lead_profile_shares_sum_to_one(df):
    prof = lead_time_profile(df)
    for scope, shares in prof.items():
        assert set(shares) <= set(LEAD_LABELS)
        assert abs(sum(shares.values()) - 1.0) < 0.01, scope


def test_cancellation_monotone_in_lead(df):
    hz = cancellation_hazard(df)["by_lead_bucket"]
    ordered = [hz[l] for l in LEAD_LABELS if l in hz]
    assert ordered == sorted(ordered), "hazard should rise with lead time by construction"
    assert 0 <= cancellation_hazard(df)["overall"] <= 1


def test_seasonality_multipliers_mean_one(df):
    s = seasonality(df)["pooled"]
    months = [v for v in s["monthly"].values() if not pd.isna(v)]
    assert abs(np.mean(months) - 1.0) < 0.05
    dows = list(s["day_of_week"].values())
    assert abs(np.mean(dows) - 1.0) < 0.05
