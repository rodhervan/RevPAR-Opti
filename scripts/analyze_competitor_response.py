"""Do real NYC hotels react to their competitive set's prices?

Pre-specified in docs/preregistration_stage2.md, Appendix A. Independent of the
simulator: it touches no model parameter.

Unit of observation: hotel i, stay night d, consecutive observation pair k
(two snapshot days on which the same hotel-stay was priced). Outcome is the log
price change. Regressor of interest is the LAGGED median log change of hotel i's
COMP SET: its K nearest hotels by overall median price (how hotels define comp
sets in practice). The market-wide median change (all other hotels) is a
separate control, or is absorbed by stay-night x observation-pair fixed effects.
Hotel fixed effects and lead-bucket dummies are always included; standard errors
are clustered by stay night.

Identification note (deviation logged in the pre-registration): with a single
city-wide comp set the comp-set change is a night-level variable and is
collinear with night x pair fixed effects; the within-night variation left is
the mechanical leave-one-out difference, which produces a spurious negative
coefficient. Hotel-specific comp sets restore within-night variation.

Usage: python scripts/analyze_competitor_response.py  -> data/calibration/nyc_competitor_response.json
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from revpar.market.calibration import snapshot_files

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "calibration" / "nyc_competitor_response.json"
K_PEERS = 8        # comp-set size (nearest by median price)
MIN_PEERS = 4      # minimum peers observed in the pair to define the comp-set change
LEAD_BUCKETS = [(0, 2), (3, 5), (6, 10), (11, 20), (21, 45), (46, 75), (76, 120)]


def bucket(lead: int) -> str:
    for lo, hi in LEAD_BUCKETS:
        if lo <= lead <= hi:
            return f"{lo}-{hi}"
    return "120+"


def build_panel(cities=("NYC",), cutoff: str | None = None) -> pd.DataFrame:
    """Change panel for one market. Comp sets are formed within each city."""
    files = snapshot_files(REPO) if cutoff is None else snapshot_files(REPO, cutoff)
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    if len(cities) > 1:
        return pd.concat([build_panel((c,), cutoff).assign(
            pair=lambda x, c=c: c + "_" + x["pair"], hotel_key=lambda x, c=c: c + "_" + x["hotel_key"].astype(str))
            for c in cities], ignore_index=True)
    df = df[df["city"] == cities[0]].copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["stay_date"] = pd.to_datetime(df["stay_date"])
    best = (df.groupby(["hotel_key", "stay_date", "snapshot_date"])["nightly_rate"]
            .min().reset_index())
    best["lead"] = (best["stay_date"] - best["snapshot_date"]).dt.days
    best = best.sort_values(["hotel_key", "stay_date", "snapshot_date"])
    g = best.groupby(["hotel_key", "stay_date"])
    best["prev_rate"] = g["nightly_rate"].shift(1)
    best["prev_snap"] = g["snapshot_date"].shift(1)
    ch = best.dropna(subset=["prev_rate"]).copy()
    ch["dlog"] = np.log(ch["nightly_rate"] / ch["prev_rate"])
    # observation pair id = (stay night, previous snapshot, this snapshot)
    ch["pair"] = (ch["stay_date"].dt.strftime("%Y%m%d") + "_"
                  + ch["prev_snap"].dt.strftime("%m%d") + "_" + ch["snapshot_date"].dt.strftime("%m%d"))
    # hotel-specific comp sets: K nearest hotels by overall median log price
    level = np.log(best.groupby("hotel_key")["nightly_rate"].median())
    peers = {h: (level.drop(h) - level[h]).abs().nsmallest(K_PEERS).index.tolist()
             for h in level.index}
    # market-wide (all others) and comp-set (peers) median change, same pair
    wide = ch.pivot_table(index="pair", columns="hotel_key", values="dlog")
    comp = np.full(len(ch), np.nan); mkt = np.full(len(ch), np.nan)
    pair_idx = {p: i for i, p in enumerate(wide.index)}
    W = wide.to_numpy(); cols = {h: j for j, h in enumerate(wide.columns)}
    for r, (h, p) in enumerate(zip(ch["hotel_key"].to_numpy(), ch["pair"].to_numpy())):
        row = W[pair_idx[p]]
        pj = [cols[q] for q in peers[h] if q in cols]
        pv = row[pj]; pv = pv[~np.isnan(pv)]
        comp[r] = np.median(pv) if len(pv) >= MIN_PEERS else np.nan
        others = np.delete(row, cols[h]); others = others[~np.isnan(others)]
        mkt[r] = np.median(others) if len(others) >= 5 else np.nan
    ch["comp_dlog"] = comp; ch["mkt_dlog"] = mkt
    # lag within hotel-stay: previous pair's own, comp-set and market change
    ch = ch.sort_values(["hotel_key", "stay_date", "snapshot_date"])
    g2 = ch.groupby(["hotel_key", "stay_date"])
    ch["own_dlog_lag"] = g2["dlog"].shift(1)
    ch["comp_dlog_lag"] = g2["comp_dlog"].shift(1)
    ch["mkt_dlog_lag"] = g2["mkt_dlog"].shift(1)
    ch["bucket"] = ch["lead"].map(bucket)
    ch["night"] = ch["stay_date"].dt.strftime("%Y%m%d")
    return ch


def fit(formula: str, data: pd.DataFrame) -> dict:
    data = data.reset_index(drop=True)
    groups = data["night"].astype("category").cat.codes.to_numpy()
    if len(np.unique(groups)) < 2 or len(data) < 50:
        return {"n": int(len(data)), "note": "too few stay nights in this subset (lead grid 1/3/7/14/30/60 within 38 snapshot days)", "coef": {}}
    m = smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": groups})
    keep = [k for k in m.params.index if k.startswith(("comp_dlog", "own_dlog", "mkt_dlog"))]
    # ci95: b +- 1.96 se; mde80: smallest effect detectable at 5% (two-sided) with 80% power = 2.80 se
    return {"n": int(m.nobs), "r2_within": round(float(m.rsquared), 4),
            "n_clusters": int(len(np.unique(groups))),
            "coef": {k: {"b": round(float(m.params[k]), 4), "se": round(float(m.bse[k]), 4),
                         "t": round(float(m.tvalues[k]), 2), "p": round(float(m.pvalues[k]), 4),
                         "ci95": [round(float(m.params[k] - 1.96 * m.bse[k]), 4),
                                  round(float(m.params[k] + 1.96 * m.bse[k]), 4)],
                         "mde80": round(float(2.80 * m.bse[k]), 4)}
                     for k in keep}}


MARKETS = {  # name -> (cities, snapshot cutoff, output)
    "nyc": (("NYC",), None, OUT),     # frozen Appendix A test (cutoff 2026-09-21)
    # exploratory replication (pre-registration §12 plan, I13): every Portugal snapshot to 2026-09-30
    "portugal": (("LIS", "ALG"), "2026-09-30", REPO / "data" / "results" / "portugal_competitor_response.json"),
    # exploratory reruns with every snapshot through 2026-10-27 (evaluation of 10-27, component J); the frozen
    # tests above are unchanged
    "nyc_1027": (("NYC",), "2026-10-27", REPO / "data" / "results" / "nyc_competitor_response_2026-10-27.json"),
    "portugal_1027": (("LIS", "ALG"), "2026-10-27", REPO / "data" / "results" / "portugal_competitor_response_2026-10-27.json"),
}


def main() -> int:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="nyc", choices=sorted(MARKETS))
    args = ap.parse_args()
    cities, cutoff, out_path = MARKETS[args.market]
    ch = build_panel(cities, cutoff)
    lagged = ch.dropna(subset=["comp_dlog_lag", "mkt_dlog_lag", "own_dlog_lag"]).copy()
    contemp = ch.dropna(subset=["comp_dlog", "mkt_dlog", "own_dlog_lag"]).copy()
    # winsorize extreme moves (closures re-opening etc.) at 1/99 pct for robustness variant
    lo, hi = lagged["dlog"].quantile([0.01, 0.99])
    lagged_w = lagged[(lagged["dlog"] >= lo) & (lagged["dlog"] <= hi)]

    fe_pair = " + C(hotel_key) + C(pair) + C(bucket)"          # market absorbed by night x pair FE
    fe_mkt = " + mkt_dlog_lag + C(hotel_key) + C(bucket)"       # market as explicit control
    out = {
        "source": f"{'/'.join(cities)} daily snapshots, best OTA rate per hotel-stay-snapshot",
        "n_hotels": int(ch["hotel_key"].nunique()),
        "n_pairs_total": int(len(ch)),
        "comp_set": f"{K_PEERS} nearest hotels by overall median price; min {MIN_PEERS} observed",
        "spec": {
            "primary_lagged": "dlog ~ comp_dlog_lag + own_dlog_lag + hotel FE + night x pair FE + lead bucket; SE clustered by stay night",
            "lagged_market_control": "dlog ~ comp_dlog_lag + mkt_dlog_lag + own_dlog_lag + hotel FE + lead bucket",
            "contemporaneous": "dlog ~ comp_dlog + own_dlog_lag + hotel FE + night x pair FE (secondary; confounded by common shocks)",
        },
        "primary_lagged": fit("dlog ~ comp_dlog_lag + own_dlog_lag" + fe_pair, lagged),
        "primary_lagged_winsorized": fit("dlog ~ comp_dlog_lag + own_dlog_lag" + fe_pair, lagged_w),
        "lagged_market_control": fit("dlog ~ comp_dlog_lag + own_dlog_lag" + fe_mkt, lagged),
        "contemporaneous": fit("dlog ~ comp_dlog + own_dlog_lag" + fe_pair, contemp),
    }
    # heterogeneity by lead: lagged response inside vs outside 10 days
    near = lagged[lagged["lead"] <= 10]; far = lagged[lagged["lead"] > 10]
    out["by_lead"] = {"lead_le_10": fit("dlog ~ comp_dlog_lag + own_dlog_lag" + fe_pair, near),
                      "lead_gt_10": fit("dlog ~ comp_dlog_lag + own_dlog_lag" + fe_pair, far)}
    # per-hotel follow coefficient (hotel-by-hotel OLS, no FE) to show heterogeneity
    per = []
    for h, grp in lagged.groupby("hotel_key"):
        if len(grp) >= 40 and grp["comp_dlog_lag"].std() > 0:
            b = np.polyfit(grp["comp_dlog_lag"], grp["dlog"], 1)[0]
            per.append(float(b))
    per = np.array(per)
    out["per_hotel_lagged_slope"] = {"n_hotels": int(len(per)),
                                     "quantiles": {q: round(float(np.quantile(per, q)), 3)
                                                   for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                                     "share_positive": round(float((per > 0).mean()), 3)}
    if args.market != "nyc":
        out["snapshot_cutoff"] = cutoff
        out["by_city"] = {c: fit("dlog ~ comp_dlog_lag + own_dlog_lag" + fe_pair,
                                 lagged[lagged["hotel_key"].str.startswith(c + "_")]) for c in cities}
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k in ("primary_lagged", "primary_lagged_winsorized", "lagged_market_control", "contemporaneous"):
        print(k, out[k]["n"], out[k]["coef"])
    print("by_lead", {k: v["coef"] for k, v in out["by_lead"].items()})
    print("per_hotel", out["per_hotel_lagged_slope"])
    print(f"saved -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
