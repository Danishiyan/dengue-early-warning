"""Tests for joining the two dengue sources."""

import pandas as pd
import pytest

from src.combine_data import HISTORY, NDCU, combine, combine_files
from src.features import RECENT_WEEKS, clean


def history(last_week: str = "2026-09-07", weeks: int = 12) -> pd.DataFrame:
    """Two areas with 10 cases in every week."""
    mondays = pd.date_range(end=last_week, periods=weeks, freq="7D")
    iso = mondays.isocalendar()
    frames = [
        pd.DataFrame(
            {
                "year": iso["year"].astype(int).to_numpy(),
                "week": iso["week"].astype(int).to_numpy(),
                "start_date": mondays,
                "end_date": mondays + pd.Timedelta(days=6),
                "district": area,
                "cases": 10,
            }
        )
        for area in ["Colombo", "Kandy"]
    ]
    return pd.concat(frames, ignore_index=True)


def ndcu(first_week: str = "2026-08-31", weeks: int = 4) -> pd.DataFrame:
    """The same two areas with 50 cases in every week."""
    mondays = pd.date_range(first_week, periods=weeks, freq="7D")
    frames = [
        pd.DataFrame({"start_date": mondays, "district": area, "cases": 50, "report_week": mondays})
        for area in ["Colombo", "Kandy"]
    ]
    return pd.concat(frames, ignore_index=True)


def test_ndcu_wins_and_new_weeks_are_added():
    df = combine(history(), ndcu())
    colombo = df[df["district"] == "Colombo"].set_index("start_date")
    assert colombo.loc["2026-08-24", ["cases", "source"]].tolist() == [10, HISTORY]
    assert colombo.loc["2026-08-31", ["cases", "source"]].tolist() == [50, NDCU]
    assert colombo.index.max() == pd.Timestamp("2026-09-21")
    assert not df.duplicated(["district", "start_date"]).any()


def test_week_numbers_continue():
    df = combine(history(), ndcu())
    colombo = df[df["district"] == "Colombo"]
    assert colombo["week"].tail(3).tolist() == [37, 38, 39]
    assert (colombo["end_date"] - colombo["start_date"]).dt.days.eq(6).all()


def test_gap_between_the_sources_is_refused():
    with pytest.raises(ValueError, match="no data between 2026-09-07 and 2026-09-21"):
        combine(history(), ndcu("2026-09-21"))


def test_different_areas_are_refused():
    with pytest.raises(ValueError, match="Kandy"):
        combine(history(), ndcu().query("district == 'Colombo'"))


def test_combining_twice_changes_nothing(tmp_path):
    raw_csv, ndcu_csv = tmp_path / "raw.csv", tmp_path / "ndcu.csv"
    history().to_csv(raw_csv, index=False)
    ndcu().to_csv(ndcu_csv, index=False)
    combine_files(raw_csv, ndcu_csv)
    once = raw_csv.read_bytes()
    combine_files(raw_csv, ndcu_csv)
    assert raw_csv.read_bytes() == once


def test_weeks_from_the_reports_are_not_skipped():
    df = clean(combine(history(), ndcu()))
    assert not df["is_recent"].any()


def test_history_weeks_after_the_last_report_are_skipped():
    """If the reports stop and denguedatahub goes on, its newest weeks are incomplete again."""
    df = clean(combine(history("2026-10-12", weeks=20), ndcu()))
    skipped = sorted(df.loc[df["is_recent"], "start_date"].unique())
    assert skipped == list(pd.date_range("2026-09-28", periods=3, freq="7D"))


def test_without_reports_the_newest_weeks_are_still_skipped():
    df = clean(history())
    assert df.loc[df["is_recent"], "start_date"].nunique() == RECENT_WEEKS
