"""Calibrate transferable demand shapes from the Antonio et al. (2019) dataset.

Estimates the four behavioral components of the transfer-and-rescale design:

1. Price elasticity      — log-log OLS of daily bookings on mean ADR, with
                           month / day-of-week / year (/ hotel) controls.
2. Lead-time profile     — share of bookings arriving per lead-time bucket.
3. Cancellation hazard   — P(cancel) per lead-time bucket and deposit type.
4. Seasonality           — monthly and day-of-week demand multipliers
                           (normalized to mean 1).

All outputs are dimensionless shares, rates, or ratios — the properties
assumed to transfer across markets. Levels (base demand, price scale) are
deliberately NOT estimated here; they are pinned to the target market
(NYC occupancy anchors, snapshot price distributions) at simulation time.

Known caveat, to be stated in the thesis: prices in observational booking
data respond to demand (endogeneity), so the OLS elasticity is biased toward
zero relative to the true causal elasticity. We therefore treat the point
estimate as a lower bound on |elasticity| and run the model comparison over
a sensitivity range around it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Bucket edges aligned with the snapshot pipeline's lead-time grid.
LEAD_BUCKETS = [0, 1, 3, 7, 14, 30, 60, 90, 10_000]
LEAD_LABELS = ["0-1", "2-3", "4-7", "8-14", "15-30", "31-60", "61-90", "90+"]

MONTH_ORDER = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]


def load_bookings(path: str | Path) -> pd.DataFrame:
    """Load and clean the bookings CSV.

    Drops rows with non-positive or extreme ADR (the dataset has a lone
    5400 outlier and a few negatives) and constructs arrival_date,
    day-of-week, and lead-time bucket columns.
    """
    df = pd.read_csv(path)
    n_raw = len(df)
    df = df[(df["adr"] > 0) & (df["adr"] < 1000)].copy()

    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str)
        + "-" + df["arrival_date_month"]
        + "-" + df["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d",
    )
    df["dow"] = df["arrival_date"].dt.day_name()
    df["lead_bucket"] = pd.cut(
        df["lead_time"], bins=LEAD_BUCKETS, labels=LEAD_LABELS,
        right=True, include_lowest=True,
    )
    df.attrs["n_raw"] = n_raw
    df.attrs["n_clean"] = len(df)
    return df


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS via lstsq; returns (coefficients, standard errors)."""
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - rank, 1)
    sigma2 = resid @ resid / dof
    XtX_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(XtX_inv) * sigma2, 0, None))
    return beta, se


def estimate_elasticity(df: pd.DataFrame, hotel: str | None = None) -> dict:
    """Log-log regression of daily booking counts on daily mean ADR.

    Demand cells are (hotel, arrival_date): the number of bookings made for
    that stay date at that hotel, paired with the mean ADR of those bookings.
    Controls: arrival month, day of week, year, and hotel (when pooled).
    """
    d = df if hotel is None else df[df["hotel"] == hotel]
    cells = (
        d.groupby(["hotel", "arrival_date"])
        .agg(bookings=("adr", "size"), adr=("adr", "mean"))
        .reset_index()
    )
    cells["month"] = cells["arrival_date"].dt.month
    cells["dow"] = cells["arrival_date"].dt.dayofweek
    cells["year"] = cells["arrival_date"].dt.year

    y = np.log(cells["bookings"].to_numpy(dtype=float))
    controls = pd.get_dummies(
        cells[["month", "dow", "year"] + (["hotel"] if hotel is None else [])]
        .astype(str),
        drop_first=True, dtype=float,
    )
    X = np.column_stack([
        np.ones(len(cells)),
        np.log(cells["adr"].to_numpy(dtype=float)),
        controls.to_numpy(),
    ])
    beta, se = _ols(y, X)
    return {
        "elasticity": round(float(beta[1]), 3),
        "std_error": round(float(se[1]), 3),
        "n_cells": len(cells),
        "scope": hotel or "pooled",
    }


def estimate_elasticity_within(df: pd.DataFrame) -> dict:
    """Within-stay-night elasticity: bookings vs ADR across lead-time buckets.

    Cells are (hotel, arrival_date, lead_bucket). Hotel x stay-night fixed
    effects are absorbed by demeaning within (hotel, arrival_date), so each
    night's overall demand level cancels out; identification comes from how
    bookings respond to price differences along that night's booking curve.
    Lead-bucket dummies control for the natural arrival profile.

    This addresses the simultaneity that flips the naive OLS sign (hotels
    price high on high-demand nights). Remaining caveats: room-type mix and
    intertemporal substitution along the curve are not controlled.
    """
    cells = (
        df.groupby(["hotel", "arrival_date", "lead_bucket"], observed=True)
        .agg(bookings=("adr", "size"), adr=("adr", "mean"))
        .reset_index()
    )
    cells["log_b"] = np.log(cells["bookings"].astype(float))
    cells["log_p"] = np.log(cells["adr"].astype(float))
    bucket_d = pd.get_dummies(cells["lead_bucket"], drop_first=True, dtype=float)

    mat = pd.concat([cells[["log_b", "log_p"]], bucket_d], axis=1)
    demeaned = mat - mat.groupby(
        [cells["hotel"], cells["arrival_date"]]
    ).transform("mean")

    y = demeaned["log_b"].to_numpy()
    X = demeaned.drop(columns="log_b").to_numpy()
    beta, se = _ols(y, X)
    return {
        "elasticity": round(float(beta[0]), 3),
        "std_error": round(float(se[0]), 3),
        "n_cells": len(cells),
        "scope": "within stay-night (hotel x arrival_date FE)",
    }


def lead_time_profile(df: pd.DataFrame) -> dict:
    """Share of bookings per lead-time bucket, per hotel and pooled."""
    out: dict[str, dict[str, float]] = {}
    for scope, d in [("pooled", df), *df.groupby("hotel")]:
        shares = d["lead_bucket"].value_counts(normalize=True).sort_index()
        out[str(scope)] = {k: round(float(v), 4) for k, v in shares.items()}
    return out


def cancellation_hazard(df: pd.DataFrame) -> dict:
    """P(cancel) by lead-time bucket, plus by deposit type and overall."""
    by_lead = df.groupby("lead_bucket", observed=True)["is_canceled"].mean()
    by_deposit = df.groupby("deposit_type")["is_canceled"].mean()
    return {
        "overall": round(float(df["is_canceled"].mean()), 4),
        "by_lead_bucket": {k: round(float(v), 4) for k, v in by_lead.items()},
        "by_deposit_type": {k: round(float(v), 4) for k, v in by_deposit.items()},
    }


def seasonality(df: pd.DataFrame) -> dict:
    """Monthly and day-of-week demand multipliers (mean-1 normalized).

    Computed on daily booking counts so that unequal month lengths and the
    dataset's uneven month coverage (Jul 2015 - Aug 2017) do not distort
    the multipliers.
    """
    daily = df.groupby(["hotel", "arrival_date"]).size().rename("bookings").reset_index()
    daily["month"] = daily["arrival_date"].dt.month_name()
    daily["dow"] = daily["arrival_date"].dt.day_name()

    out: dict[str, dict] = {}
    for scope, d in [("pooled", daily), *daily.groupby("hotel")]:
        m = d.groupby("month")["bookings"].mean()
        m = (m / m.mean()).reindex(MONTH_ORDER)
        w = d.groupby("dow")["bookings"].mean()
        w = (w / w.mean()).reindex(
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
             "Saturday", "Sunday"]
        )
        out[str(scope)] = {
            "monthly": {k: round(float(v), 3) for k, v in m.items()},
            "day_of_week": {k: round(float(v), 3) for k, v in w.items()},
        }
    return out


def calibrate(path: str | Path) -> dict:
    """Run the full calibration; returns a JSON-serializable parameter set."""
    df = load_bookings(path)
    return {
        "source": {
            "dataset": "Antonio, de Almeida & Nunes (2019), Data in Brief 22:41-49",
            "file": str(path),
            "rows_raw": df.attrs["n_raw"],
            "rows_used": df.attrs["n_clean"],
            "arrival_window": [
                str(df["arrival_date"].min().date()),
                str(df["arrival_date"].max().date()),
            ],
        },
        "elasticity": {
            "naive_ols": {
                "pooled": estimate_elasticity(df),
                "city": estimate_elasticity(df, "City Hotel"),
                "resort": estimate_elasticity(df, "Resort Hotel"),
                "note": (
                    "Sign-flipped by simultaneity (hotels price high on "
                    "high-demand nights). Reported only as evidence of "
                    "endogeneity; NOT usable for simulation."
                ),
            },
            "within_stay_night": estimate_elasticity_within(df),
            "note": (
                "Use the within-stay-night estimate if negative and plausible; "
                "anchor the simulation sensitivity range to it and to the "
                "hotel-literature range (roughly -1 to -2)."
            ),
        },
        "lead_time_profile": lead_time_profile(df),
        "cancellation": cancellation_hazard(df),
        "seasonality": seasonality(df),
    }
