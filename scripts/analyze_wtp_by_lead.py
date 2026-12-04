"""Willingness-to-pay structure by lead time and segment from the 119k bookings.

Accepted prices (ADR) are a CENSORED proxy for WTP (we only see prices
customers accepted), but their shape across lead-time buckets and market
segments is the composition structure the market demand model needs:
late bookers vs early bookers, business vs leisure.

Usage: python scripts/analyze_wtp_by_lead.py  -> data/calibration/wtp_by_lead.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "Data_Gathering" / "data" / "hotel_bookings.csv"
OUT = REPO / "data" / "calibration" / "wtp_by_lead.json"

LEAD_BINS = [-1, 1, 3, 7, 14, 30, 60, 90, 10_000]
LEAD_LABELS = ["0-1", "2-3", "4-7", "8-14", "15-30", "31-60", "61-90", "90+"]
SEGMENTS = {  # collapse to two behavioral segments
    "Online TA": "leisure", "Offline TA/TO": "leisure", "Direct": "leisure",
    "Groups": "group", "Corporate": "business", "Complementary": "other",
    "Aviation": "business", "Undefined": "other",
}


def main() -> int:
    df = pd.read_csv(SRC)
    df = df[(df["adr"] > 0) & (df["adr"] < 1000)].copy()
    df["lead_bucket"] = pd.cut(df["lead_time"], LEAD_BINS, labels=LEAD_LABELS)
    df["seg2"] = df["market_segment"].map(SEGMENTS).fillna("other")
    out = {"source": "Antonio et al. 2019, adr in (0,1000)", "hotels": {}}

    for hotel, h in [("all", df), ("City Hotel", df[df.hotel == "City Hotel"]),
                     ("Resort Hotel", df[df.hotel == "Resort Hotel"])]:
        adr_q = (h.groupby("lead_bucket", observed=True)["adr"]
                 .quantile([0.1, 0.5, 0.9]).unstack().round(1))
        seg_share = (h.groupby("lead_bucket", observed=True)["seg2"]
                     .value_counts(normalize=True).unstack(fill_value=0).round(3))
        seg_adr = h.groupby("seg2")["adr"].quantile([0.1, 0.5, 0.9]).unstack().round(1)
        overall_med = float(h["adr"].median())
        out["hotels"][hotel] = {
            "n": int(len(h)),
            "adr_median_overall": round(overall_med, 1),
            "adr_quantiles_by_lead": {str(k): {"p10": float(v[0.1]), "p50": float(v[0.5]),
                                               "p90": float(v[0.9]),
                                               "p50_rel": round(float(v[0.5]) / overall_med, 3)}
                                      for k, v in adr_q.iterrows()},
            "segment_share_by_lead": {str(k): {c: float(v[c]) for c in seg_share.columns}
                                      for k, v in seg_share.iterrows()},
            "adr_quantiles_by_segment": {str(k): {"p10": float(v[0.1]), "p50": float(v[0.5]),
                                                  "p90": float(v[0.9])}
                                         for k, v in seg_adr.iterrows()},
        }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    # compact console view for the city hotel (closest to NYC)
    c = out["hotels"]["City Hotel"]
    print("City Hotel — median ADR relative to overall, and business share, by lead bucket:")
    for b in LEAD_LABELS:
        q = c["adr_quantiles_by_lead"].get(b); s = c["segment_share_by_lead"].get(b, {})
        if q:
            print(f"  {b:>6}: p50 ${q['p50']:6.1f} ({q['p50_rel']:.2f}x)  p10 ${q['p10']:5.1f}  p90 ${q['p90']:6.1f}"
                  f"   business {s.get('business', 0):.2f}  leisure {s.get('leisure', 0):.2f}  group {s.get('group', 0):.2f}")
    print("ADR by segment:", c["adr_quantiles_by_segment"])
    print(f"saved -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
