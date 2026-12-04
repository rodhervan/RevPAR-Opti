"""Empirical moments of competitor price dynamics from the NYC rate snapshots.

Purpose: ground the Stage-2 competitor archetypes and validate the market
layer against real comp-set behavior (docs/market_framework_design.md §7).

Per (hotel, stay_date) we observe the best OTA rate at several lead times
(grid 90/60/30/14/7/3/1). Consecutive observations give price CHANGES
between lead-time buckets; a hotel observed at a longer lead but missing at
a shorter one is a SELL-OUT / CLOSURE proxy.

Usage: python scripts/analyze_market_moments.py  -> data/calibration/nyc_market_moments.json
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from revpar.market.calibration import snapshot_files

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "calibration" / "nyc_market_moments.json"
LEAD_BUCKETS = [(0, 2), (3, 5), (6, 10), (11, 20), (21, 45), (46, 75), (76, 120)]


def bucket(lead: int) -> str:
    for lo, hi in LEAD_BUCKETS:
        if lo <= lead <= hi:
            return f"{lo}-{hi}"
    return "120+"


def main() -> int:
    files = snapshot_files(REPO)   # frozen cutoff, revpar.market.calibration
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df = df[df["city"] == "NYC"].copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["stay_date"] = pd.to_datetime(df["stay_date"])

    # best rate per hotel-stay-snapshot
    best = (df.groupby(["hotel_key", "stay_date", "snapshot_date"])["nightly_rate"]
            .min().reset_index())
    best["lead"] = (best["stay_date"] - best["snapshot_date"]).dt.days
    best["bucket"] = best["lead"].map(bucket)
    n_hotels = best["hotel_key"].nunique()

    # ---- 1. price changes between consecutive observations of the same hotel-stay
    best = best.sort_values(["hotel_key", "stay_date", "snapshot_date"])
    g = best.groupby(["hotel_key", "stay_date"])
    best["prev_rate"] = g["nightly_rate"].shift(1)
    best["prev_lead"] = g["lead"].shift(1)
    ch = best.dropna(subset=["prev_rate"]).copy()
    ch["dlog"] = np.log(ch["nightly_rate"] / ch["prev_rate"])
    ch["days"] = (ch["prev_lead"] - ch["lead"]).clip(lower=1)
    ch["dlog_per_day"] = ch["dlog"] / ch["days"]
    ch["pct"] = ch["nightly_rate"] / ch["prev_rate"] - 1.0

    changes = {
        "n_pairs": int(len(ch)),
        "share_unchanged": float((ch["pct"].abs() < 0.005).mean()),
        "pct_change_quantiles": {q: round(float(ch["pct"].quantile(q)), 4)
                                  for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "share_drop_gt20pct": float((ch["pct"] < -0.20).mean()),
        "share_rise_gt20pct": float((ch["pct"] > 0.20).mean()),
        "abs_dlog_per_day_median": round(float(ch["dlog_per_day"].abs().median()), 4),
        "abs_dlog_per_day_p90": round(float(ch["dlog_per_day"].abs().quantile(0.9)), 4),
    }
    # direction by lead bucket of the later observation (toward arrival)
    by_bucket = {}
    for b, grp in ch.groupby("bucket"):
        by_bucket[b] = {"n": int(len(grp)),
                        "median_pct_change": round(float(grp["pct"].median()), 4),
                        "share_up": round(float((grp["pct"] > 0.005).mean()), 3),
                        "share_down": round(float((grp["pct"] < -0.005).mean()), 3)}
    # weekday vs weekend stay nights
    ch["dow"] = ch["stay_date"].dt.dayofweek
    dir_dow = {}
    for name, mask in (("weekday_stay", ch["dow"] < 4), ("fri_sat_stay", ch["dow"].isin([4, 5]))):
        grp = ch[mask]
        dir_dow[name] = {"median_pct_change": round(float(grp["pct"].median()), 4),
                         "share_up": round(float((grp["pct"] > 0.005).mean()), 3)}

    # ---- 2. sell-out / closure proxy: present at lead >= 7, missing at lead <= 3
    stays = best.groupby(["hotel_key", "stay_date"])["lead"].agg(["min", "max"]).reset_index()
    # only stays whose window is fully observed (arrival passed) and had a long-lead obs
    last_snap = best["snapshot_date"].max()
    complete = stays[(stays["stay_date"] <= last_snap) & (stays["max"] >= 7)]
    sellout_proxy = float((complete["min"] > 3).mean()) if len(complete) else float("nan")

    # ---- 3. dispersion toward arrival: within-night cross-hotel IQR by lead bucket
    disp = {}
    for b, grp in best.groupby("bucket"):
        iqrs = grp.groupby(["stay_date", "snapshot_date"])["nightly_rate"] \
                  .agg(lambda s: s.quantile(0.75) - s.quantile(0.25) if len(s) >= 15 else np.nan).dropna()
        meds = grp.groupby(["stay_date", "snapshot_date"])["nightly_rate"] \
                  .agg(lambda s: s.median() if len(s) >= 15 else np.nan).dropna()
        if len(iqrs):
            disp[b] = {"n_nights": int(len(iqrs)), "median_iqr": round(float(iqrs.median()), 1),
                       "median_price": round(float(meds.median()), 1),
                       "iqr_over_median": round(float((iqrs / meds).median()), 3)}

    out = {
        "source": "NYC daily snapshots, best OTA rate per hotel-stay-snapshot",
        "n_hotels": int(n_hotels), "n_snapshot_days": int(best["snapshot_date"].nunique()),
        "n_hotel_stay_observations": int(len(best)),
        "price_changes_between_consecutive_observations": changes,
        "change_direction_by_lead_bucket_of_later_obs": by_bucket,
        "change_direction_by_stay_dow": dir_dow,
        "sellout_or_closure_proxy_share": round(sellout_proxy, 4),
        "sellout_proxy_definition": "stay observed at lead>=7 but never at lead<=3 (arrival passed)",
        "within_night_dispersion_by_lead_bucket": disp,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nsaved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
