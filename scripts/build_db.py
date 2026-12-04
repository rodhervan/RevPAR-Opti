"""Compile all daily snapshot CSVs into one local SQLite DB for analysis.

The CSVs in data/snapshots/ are the source of truth (text, git-friendly);
the DB is a derived, gitignored artifact. Safe to re-run any time.

Usage:
    python scripts/build_db.py            # -> data/rates.sqlite
"""

from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = REPO_ROOT / "data" / "snapshots"
DB_PATH = REPO_ROOT / "data" / "rates.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS rates (
    snapshot_date   TEXT NOT NULL,
    source          TEXT NOT NULL,
    city            TEXT NOT NULL,
    hotel_key       TEXT NOT NULL,
    hotel_name      TEXT NOT NULL,
    stay_date       TEXT NOT NULL,
    check_out       TEXT NOT NULL,
    lead_time_days  INTEGER NOT NULL,
    nights          INTEGER NOT NULL,
    adults          INTEGER NOT NULL,
    ota_code        TEXT NOT NULL,
    ota_name        TEXT,
    nightly_rate    REAL NOT NULL,
    tax             REAL,
    currency        TEXT NOT NULL,
    fetched_at_utc  TEXT,
    PRIMARY KEY (snapshot_date, source, hotel_key, stay_date, ota_code)
);
CREATE INDEX IF NOT EXISTS idx_rates_hotel_stay ON rates (hotel_key, stay_date);
CREATE INDEX IF NOT EXISTS idx_rates_leadtime ON rates (stay_date, lead_time_days);
"""


def main() -> int:
    files = sorted(SNAPSHOT_DIR.glob("*.csv"))
    if not files:
        print(f"No snapshot CSVs found in {SNAPSHOT_DIR}", file=sys.stderr)
        return 1

    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    total = 0
    for path in files:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        con.executemany(
            """INSERT OR REPLACE INTO rates VALUES (
                :snapshot_date, :source, :city, :hotel_key, :hotel_name,
                :stay_date, :check_out, :lead_time_days, :nights, :adults,
                :ota_code, :ota_name, :nightly_rate,
                NULLIF(:tax, ''), :currency, :fetched_at_utc)""",
            rows,
        )
        total += len(rows)
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM rates").fetchone()[0]
    con.close()
    print(f"Loaded {total} rows from {len(files)} files -> {DB_PATH} ({n} unique rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
