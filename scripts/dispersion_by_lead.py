"""Does price dispersion across comparable hotels widen toward arrival? (author's question, 2026-10-31)

The §7/§19 hold-out row "near-arrival dispersion higher than mid-window" was measured on the frozen NYC
tape (38 snapshot days to 2026-09-21). This script re-measures the same statistic, the within-night
IQR/median inside comp sets of 4 price-adjacent hotels (validate_market.matched_dispersion), on data the
row never saw:
  - NYC snapshots after the calibration cutoff (2026-09-22 to the latest file);
  - NYC full period, split by weekday/weekend stay and by price tier;
  - Lisbon and Algarve (data/snapshots/*_portugal.csv, from 2026-08-24).
For each sample: dispersion at every observed lead (1, 3, 7, 14, 30 days) and a stay-night bootstrap of
the lead-1 minus lead-14 difference.

Output: data/results/dispersion_by_lead.csv
Usage : python scripts/dispersion_by_lead.py [--boot 100]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from validate_market import GRID, matched_dispersion  # noqa: E402

CUTOFF = pd.Timestamp("2026-09-21")             # last snapshot day of the frozen calibration tape
LEADS = {"0-2": 1, "3-5": 3, "6-10": 7, "11-20": 14, "21-45": 30}


def load(city: str) -> pd.DataFrame:
    pattern = "*_portugal.csv" if city in ("LIS", "ALG") else "20*.csv"
    files = [f for f in sorted((REPO / "data" / "snapshots").glob(pattern))
             if (city in ("LIS", "ALG")) == f.name.endswith("_portugal.csv")]
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df = df[df["city"] == city].copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["stay_date"] = pd.to_datetime(df["stay_date"])
    return df


def tape(df: pd.DataFrame, min_healthy: int) -> pd.DataFrame:
    """Same construction as validate_market.empirical_tape, for any city and period."""
    best = df.groupby(["hotel_key", "stay_date", "snapshot_date"])["nightly_rate"].min().reset_index()
    best["lead"] = (best["stay_date"] - best["snapshot_date"]).dt.days
    best = best[best["lead"].isin(GRID)]
    healthy = best.groupby(["snapshot_date", "lead"])["hotel_key"].nunique()
    healthy = set(healthy[healthy >= min_healthy].index)
    rows = []
    for (h, d), grp in best.groupby(["hotel_key", "stay_date"]):
        seen = dict(zip(grp["lead"], grp["nightly_rate"]))
        for L in GRID:
            if (d - pd.Timedelta(days=L), L) not in healthy:
                continue
            rows.append({"hotel": h, "night": d.strftime("%Y%m%d"), "lead": L,
                         "price": seen.get(L, np.nan), "available": L in seen})
    return pd.DataFrame(rows)


def boot_diff(t: pd.DataFrame, n_boot: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    nights = t["night"].unique()
    out = []
    for i in range(n_boot):
        cnt = pd.Series(rng.choice(nights, len(nights), replace=True)).value_counts()
        parts = []
        for k in range(1, cnt.max() + 1):
            sel = t[t["night"].isin(cnt[cnt >= k].index)].copy()
            sel["night"] = sel["night"] + f"_{k}"
            parts.append(sel)
        d = matched_dispersion(pd.concat(parts), draws=5, seed=i)
        if "0-2" in d and "11-20" in d:
            out.append(d["0-2"]["iqr_over_median"] - d["11-20"]["iqr_over_median"])
    out = np.array(out)
    return float(np.mean(out)), float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def row(name: str, t: pd.DataFrame, n_boot: int) -> dict:
    d = matched_dispersion(t)
    r = {"sample": name, "hotels": t["hotel"].nunique(), "nights": t["night"].nunique()}
    for b, L in LEADS.items():
        r[f"lead_{L}"] = round(d[b]["iqr_over_median"], 4) if b in d else np.nan
    m, lo, hi = boot_diff(t, n_boot)
    r.update(diff_1_minus_14=round(r["lead_1"] - r["lead_14"], 4), boot_lo=round(lo, 4), boot_hi=round(hi, 4))
    print(r, flush=True)
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=100)
    a = ap.parse_args()
    nyc = load("NYC")
    rows = []
    full = tape(nyc, 50)
    rows.append(row("NYC calibration tape (to 09-21)", tape(nyc[nyc.snapshot_date <= CUTOFF], 50), a.boot))
    rows.append(row("NYC new data (09-22 onward)", tape(nyc[nyc.snapshot_date > CUTOFF], 50), a.boot))
    wd = pd.to_datetime(full["night"]).dt.dayofweek
    rows.append(row("NYC all, weekday stays (Sun-Thu)", full[wd.isin([6, 0, 1, 2, 3])], a.boot))
    rows.append(row("NYC all, weekend stays (Fri-Sat)", full[wd.isin([4, 5])], a.boot))
    rank = full[full.available].groupby("hotel")["price"].median().sort_values().index
    half = len(rank) // 2
    rows.append(row("NYC all, cheaper half of hotels", full[full.hotel.isin(rank[:half])], a.boot))
    rows.append(row("NYC all, pricier half of hotels", full[full.hotel.isin(rank[half:])], a.boot))
    for city, name in (("LIS", "Lisbon"), ("ALG", "Algarve")):
        rows.append(row(name, tape(load(city), 25), a.boot))
    out = REPO / "data" / "results" / "dispersion_by_lead.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
