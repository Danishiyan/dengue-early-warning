"""Tests for the weekly data-quality check."""

import pandas as pd

from src.check_data import data_age_weeks, validate

AREAS = [f"Area{i}" for i in range(26)]


def good_data(weeks: int = 6) -> pd.DataFrame:
    """26 areas, regular weekly reporting from 2010, non-negative integer cases."""
    dates = pd.date_range("2010-01-04", periods=weeks, freq="7D")
    rows = []
    for area in AREAS:
        for i, d in enumerate(dates):
            rows.append(
                {
                    "year": d.year,
                    "week": i + 1,
                    "start_date": d,
                    "end_date": d + pd.Timedelta(days=6),
                    "district": area,
                    "cases": i,
                }
            )
    return pd.DataFrame(rows)


def test_good_data_has_no_problems():
    assert validate(good_data()) == []


def test_duplicate_row_is_reported():
    df = good_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    assert any("duplicate" in p for p in validate(df))


def test_negative_cases_is_reported():
    df = good_data()
    df.loc[0, "cases"] = -5
    assert any("negative" in p for p in validate(df))


def test_missing_column_is_reported():
    df = good_data().drop(columns=["week"])
    assert any("missing column" in p and "week" in p for p in validate(df))


def test_25_areas_is_reported():
    df = good_data()
    df = df[df["district"] != "Area0"]
    assert any("25 area" in p for p in validate(df))


def test_14_day_gap_is_reported():
    df = good_data(weeks=6)
    missing_date = df["start_date"].unique()[2]  # drop one whole reporting week, all areas
    df = df[df["start_date"] != missing_date]
    assert any("gap of 14 days" in p for p in validate(df))


def test_data_age_weeks_computes_whole_weeks():
    df = good_data(weeks=3)
    newest = df["start_date"].max()
    today = (newest + pd.Timedelta(days=10)).date()  # 1 whole week plus 3 extra days
    assert data_age_weeks(df, today) == 1
