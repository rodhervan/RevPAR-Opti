"""How variable are daily bookings in the City Hotel data, compared with the simulator's arrival law? (2026-11-07)

Statistic: Pearson dispersion of bookings by days to arrival (1-30) around each night's own booking curve
(sum of (O-E)^2/E over nights and leads, divided by its degrees of freedom; a Poisson count gives 1). Conditioning on
each night's total removes differences in the level of demand between nights, as m-bar does in the simulator.
Rows: all bookings; booking curve by month; without the Groups segment; curve by month and weekday; and bookings
that look like one party (same night, lead, rate, agent, company and segment) counted once. The simulator rows draw
N_t = round(m-bar * Lambda * omega_t * U_t), U_t ~ U(0.5, 1.5), at the instance's volume (Lambda = 548).
Usage : python scripts/arrival_dispersion.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from revpar.market.config import V2_ARRIVAL_PROFILE, V2_BASE_ARRIVALS  # noqa: E402
from revpar.market.demand import lead_weights  # noqa: E402

MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}
PARTY = ["night", "lead_time", "adr", "agent", "company", "market_segment"]


def dispersion(counts: pd.DataFrame, keys: pd.Series | None = None) -> float:
    keys = pd.Series(0, index=counts.index) if keys is None else keys
    x2, dof = 0.0, 0
    for _, idx in counts.groupby(keys).groups.items():
        s = counts.loc[idx]
        p = s.sum(0) / s.values.sum()
        keep = (p > 0).values
        e = np.outer(s.sum(1), p[keep])
        x2 += ((s.values[:, keep] - e) ** 2 / e).sum()
        dof += (len(s) - 1) * (keep.sum() - 1)
    return x2 / dof


def table(d: pd.DataFrame) -> pd.DataFrame:
    m = d.groupby(["night", "lead_time"]).size().unstack(fill_value=0).reindex(columns=range(1, 31), fill_value=0)
    return m[m.sum(1) > 0]


def main() -> int:
    df = pd.read_csv(ROOT / "Data_Gathering" / "data" / "hotel_bookings.csv")
    df = df[df.hotel == "City Hotel"].copy()
    df["night"] = pd.to_datetime(dict(year=df.arrival_date_year, month=df.arrival_date_month.map(MONTHS),
                                      day=df.arrival_date_day_of_month))
    df = df[(df.lead_time >= 1) & (df.lead_time <= 30)]
    month = lambda ix: pd.Series(ix.month, index=ix)                       # noqa: E731
    month_wd = lambda ix: pd.Series(ix.month * 10 + ix.dayofweek, index=ix)  # noqa: E731
    ng = df[df.market_segment != "Groups"]
    party = ng.drop_duplicates(PARTY)
    rows = []
    for label, d, key in [("all bookings, one booking curve", df, None),
                          ("all bookings, curve by month", df, month),
                          ("without Groups segment, one curve", ng, None),
                          ("without Groups segment, curve by month", ng, month),
                          ("without Groups segment, curve by month and weekday", ng, month_wd),
                          ("parties counted once, curve by month", party, month),
                          ("parties counted once, curve by month and weekday", party, month_wd)]:
        m = table(d)
        rows.append((label, len(m), m.sum(1).mean(), dispersion(m, None if key is None else key(m.index))))
    om = np.array([lead_weights(V2_ARRIVAL_PROFILE, 30)[k] for k in range(1, 31)])
    rng = np.random.default_rng(0)
    base = 0.5 * (V2_BASE_ARRIVALS[1] + V2_BASE_ARRIVALS[2])
    for label, scale in [("simulator, instance volume (548 per night)", base),
                         ("simulator scaled to about 30 per night", base * 30 / 548)]:
        mbar = rng.uniform(0.7, 1.3, 2000)
        n = np.maximum(0, np.round(mbar[:, None] * scale * 30 * om[None, :] * rng.uniform(0.5, 1.5, (2000, 30))))
        m = pd.DataFrame(n[n.sum(1) > 0])
        rows.append((label, len(m), m.sum(1).mean(), dispersion(m)))
    out = pd.DataFrame(rows, columns=["rows", "nights", "mean_per_night", "dispersion"])
    path = ROOT / "data" / "results" / "arrival_dispersion.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("saved", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
