"""Unit tests for the snapshot pipeline (no network access needed)."""

from __future__ import annotations

import csv
from datetime import date

import pytest

from revpar.data_gathering.config import HarvestConfig
from revpar.data_gathering.harvest import (
    CSV_FIELDS,
    Hotel,
    harvest,
    load_universe,
    stay_dates,
)
from revpar.data_gathering.sources.base import RateQuote, SourceError, SourceUnavailable


class FakeSource:
    """Deterministic source: two OTA quotes per request, or a failure."""

    name = "fake"

    def __init__(self, fail_keys: set[str] | None = None) -> None:
        self.fail_keys = fail_keys or set()
        self.calls: list[tuple[str, date, date]] = []

    def fetch_rates(self, hotel_key, check_in, check_out):
        self.calls.append((hotel_key, check_in, check_out))
        if hotel_key in self.fail_keys:
            raise SourceError("boom")
        return [
            RateQuote("BookingCom", "Booking.com", 100.0, None, "USD"),
            RateQuote("Agoda", "Agoda.com", 95.5, 12.0, "USD"),
        ]


@pytest.fixture
def universe_csv(tmp_path):
    path = tmp_path / "universe.csv"
    path.write_text(
        "city,source,hotel_key,hotel_name,active\n"
        'NYC,xotelo,g1-d1,"Hotel One",1\n'
        'NYC,xotelo,g1-d2,"Hotel Two, The",1\n'
        'PAR,xotelo,g2-d3,"Hotel Three",1\n'
        'NYC,xotelo,g1-d4,"Inactive Hotel",0\n',
        encoding="utf-8",
    )
    return path


def make_cfg(universe_csv, tmp_path, **overrides):
    defaults = dict(
        universe_path=universe_csv,
        output_dir=tmp_path / "snapshots",
        lead_time_grid=(1, 7),
        request_pause_s=0.0,
    )
    defaults.update(overrides)
    return HarvestConfig(**defaults)


def test_load_universe_filters_active_and_city(universe_csv):
    all_hotels = load_universe(universe_csv)
    assert [h.hotel_key for h in all_hotels] == ["g1-d1", "g1-d2", "g2-d3"]
    nyc = load_universe(universe_csv, cities=("NYC",))
    assert [h.hotel_key for h in nyc] == ["g1-d1", "g1-d2"]
    assert nyc[1].hotel_name == "Hotel Two, The"  # comma survives CSV quoting


def test_load_universe_empty_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("city,source,hotel_key,hotel_name,active\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_universe(path)


def test_stay_dates_lead_time_math():
    snap = date(2026, 8, 6)
    grid = stay_dates(snap, (1, 30, 90))
    assert grid == [
        (1, date(2026, 8, 7)),
        (30, date(2026, 9, 5)),
        (90, date(2026, 11, 4)),
    ]
    for lead, stay in grid:
        assert (stay - snap).days == lead


def test_harvest_writes_expected_rows(universe_csv, tmp_path):
    cfg = make_cfg(universe_csv, tmp_path)
    source = FakeSource()
    outs = harvest(source, cfg, snapshot=date(2026, 8, 6))

    assert [o.name for o in outs] == ["2026-08-06.csv"]
    out = outs[0]
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 3 active hotels x 2 lead times x 2 OTAs
    assert len(rows) == 12
    assert list(rows[0].keys()) == CSV_FIELDS
    assert rows[0]["nights"] == "1"
    assert {r["ota_code"] for r in rows} == {"BookingCom", "Agoda"}
    one_night = [r for r in rows if r["lead_time_days"] == "1"][0]
    assert one_night["stay_date"] == "2026-08-07"
    assert one_night["check_out"] == "2026-08-08"
    # rows are sorted (city, hotel_key, stay_date, ota_code) for stable diffs
    keys = [(r["city"], r["hotel_key"], r["stay_date"], r["ota_code"]) for r in rows]
    assert keys == sorted(keys)
    by_ota = {r["ota_code"]: r for r in rows}
    assert by_ota["Agoda"]["tax"] == "12.0"
    assert by_ota["BookingCom"]["tax"] == ""


def test_harvest_survives_partial_failures(universe_csv, tmp_path):
    cfg = make_cfg(universe_csv, tmp_path)
    source = FakeSource(fail_keys={"g1-d1"})
    out = harvest(source, cfg, snapshot=date(2026, 8, 6))[0]
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8  # 2 surviving hotels x 2 lead times x 2 OTAs
    assert not any(r["hotel_key"] == "g1-d1" for r in rows)


def test_harvest_splits_markets_into_suffixed_files(tmp_path):
    path = tmp_path / "universe.csv"
    path.write_text(
        "city,source,hotel_key,hotel_name,active\n"
        'NYC,xotelo,g1-d1,"NY Hotel",1\n'
        'LIS,xotelo,g2-d2,"Lisbon Hotel",1\n'
        'ALG,xotelo,g3-d3,"Algarve Hotel",1\n',
        encoding="utf-8",
    )
    cfg = make_cfg(path, tmp_path)
    outs = harvest(FakeSource(), cfg, snapshot=date(2026, 8, 24))
    assert [o.name for o in outs] == ["2026-08-24.csv", "2026-08-24_portugal.csv"]

    with open(outs[0], newline="", encoding="utf-8") as f:
        default_rows = list(csv.DictReader(f))
    with open(outs[1], newline="", encoding="utf-8") as f:
        pt_rows = list(csv.DictReader(f))
    assert {r["city"] for r in default_rows} == {"NYC"}
    assert {r["city"] for r in pt_rows} == {"LIS", "ALG"}
    assert len(default_rows) == 4 and len(pt_rows) == 8


def test_harvest_all_failures_raises(universe_csv, tmp_path):
    cfg = make_cfg(universe_csv, tmp_path)
    source = FakeSource(fail_keys={"g1-d1", "g1-d2", "g2-d3"})
    with pytest.raises(RuntimeError):
        harvest(source, cfg, snapshot=date(2026, 8, 6))


class EmptySource:
    """Upstream silent break: every request 'succeeds' with no quotes."""

    name = "empty"

    def __init__(self) -> None:
        self.calls = 0

    def fetch_rates(self, hotel_key, check_in, check_out):
        self.calls += 1
        return []


def test_preflight_aborts_fast_on_empty_source(universe_csv, tmp_path):
    cfg = make_cfg(universe_csv, tmp_path, preflight_hotels=2)
    source = EmptySource()
    with pytest.raises(SourceUnavailable):
        harvest(source, cfg, snapshot=date(2026, 8, 6))
    assert source.calls == 2                      # only the probes, not the full grid
    assert not (tmp_path / "snapshots").exists()  # nothing written


def test_preflight_aborts_when_probes_all_fail(universe_csv, tmp_path):
    cfg = make_cfg(universe_csv, tmp_path, preflight_hotels=3)
    source = FakeSource(fail_keys={"g1-d1", "g1-d2", "g2-d3"})
    with pytest.raises(SourceUnavailable):
        harvest(source, cfg, snapshot=date(2026, 8, 6))
    assert len(source.calls) == 3


def test_preflight_passes_if_any_probe_has_quotes(universe_csv, tmp_path):
    cfg = make_cfg(universe_csv, tmp_path, preflight_hotels=3)
    source = FakeSource(fail_keys={"g1-d1"})       # first probe fails, second answers
    out = harvest(source, cfg, snapshot=date(2026, 8, 6))[0]
    with open(out, newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 8


def test_harvest_is_idempotent_per_day(universe_csv, tmp_path):
    cfg = make_cfg(universe_csv, tmp_path)
    harvest(FakeSource(), cfg, snapshot=date(2026, 8, 6))
    out = harvest(FakeSource(), cfg, snapshot=date(2026, 8, 6))[0]
    with open(out, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12  # rewritten, not appended
