"""Tests for extending the weather table. Nothing is downloaded."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import weather_update as wu

AREAS = list(wu.WEATHER["locations"])
LAST_SAVED = "2026-11-28"


def weather(start: str, end: str, rain: float = 1.0) -> pd.DataFrame:
    """Every area with the same weather on every day."""
    days = pd.date_range(start, end)
    table = pd.MultiIndex.from_product([AREAS, days], names=["district", "date"]).to_frame(
        index=False
    )
    return table.assign(
        precipitation_sum=rain, temperature_2m_mean=27.0, relative_humidity_2m_mean=80
    )


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "weather_daily.csv"
    weather("2026-10-01", LAST_SAVED).to_csv(path, index=False)
    return path


def read(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def fake_archive(rain: float = 5.0, **changes):
    """An archive that answers any request, and remembers which days were asked for."""
    asked = []

    def fetch(locations, end_date, start_date):
        asked.append((start_date, end_date.isoformat()))
        table = weather(start_date, end_date.isoformat(), rain)
        for day in changes.get("empty_days", []):
            table.loc[table["date"] == day, "precipitation_sum"] = np.nan
        return table.assign(date=table["date"].dt.strftime("%Y-%m-%d"))

    return fetch, asked


def test_only_new_days_and_the_last_two_weeks_are_requested(saved):
    fetch, asked = fake_archive()
    wu.update(saved, today=date(2027, 1, 1), fetch=fetch)
    assert asked == [("2026-11-15", "2026-12-30")]
    table = read(saved)
    assert table["date"].max() == pd.Timestamp("2026-12-30")
    assert len(table) == len(AREAS) * 91  # 1 October to 30 December, no gaps or duplicates


def test_repeated_days_take_the_corrected_value(saved):
    fetch, _ = fake_archive(rain=5.0)
    wu.update(saved, today=date(2027, 1, 1), fetch=fetch)
    rain = read(saved).query("district == 'Colombo'").set_index("date")["precipitation_sum"]
    assert rain["2026-11-14"] == 1.0
    assert rain["2026-11-15"] == 5.0


def test_unfinished_days_at_the_end_are_left_out(saved):
    fetch, _ = fake_archive(empty_days=["2026-12-29", "2026-12-30"])
    wu.update(saved, today=date(2027, 1, 1), fetch=fetch)
    assert read(saved)["date"].max() == pd.Timestamp("2026-12-28")


def test_missing_day_in_the_middle_stops_the_run(saved):
    before = saved.read_bytes()
    fetch, _ = fake_archive(empty_days=["2026-12-10"])
    with pytest.raises(ValueError, match="missing values"):
        wu.update(saved, today=date(2027, 1, 1), fetch=fetch)
    assert saved.read_bytes() == before


def test_archive_that_lost_days_stops_the_run(saved):
    before = saved.read_bytes()
    fetch, _ = fake_archive()
    with pytest.raises(ValueError, match="ends before 2026-11-28"):
        wu.update(saved, today=date(2026, 11, 25), fetch=fetch)
    assert saved.read_bytes() == before


def test_missing_area_is_refused():
    table = weather("2026-12-01", "2026-12-05").query("district != 'Jaffna'")
    with pytest.raises(ValueError, match="Jaffna"):
        wu.check_table(table, set(AREAS))


def test_running_twice_changes_nothing(saved):
    fetch, _ = fake_archive()
    wu.update(saved, today=date(2027, 1, 1), fetch=fetch)
    once = saved.read_bytes()
    wu.update(saved, today=date(2027, 1, 1), fetch=fetch)
    assert saved.read_bytes() == once
