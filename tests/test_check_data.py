"""Tests for the weekly data-quality check."""

import pandas as pd
import requests

from src.check_data import (
    MAX_LAG,
    READY_TRIES,
    build_summary,
    copied_weeks,
    data_age_weeks,
    incomplete_weeks,
    live_data_hashes,
    mixed_up_weeks,
    needs_redeploy,
    validate,
    weather_gap,
    weeks_outside_skip,
    weeks_used_today,
)
from src.features import RECENT_WEEKS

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


def steady_data(weeks: int = 12, level: int = 100) -> pd.DataFrame:
    """26 areas reporting a steady `level` cases every week."""
    df = good_data(weeks)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["cases"] = level
    return df


def test_steady_reporting_has_no_incomplete_weeks():
    assert incomplete_weeks(steady_data()) == []


def test_many_areas_dropping_in_the_newest_week_is_flagged():
    df = steady_data()
    newest = df["start_date"].max()
    df.loc[(df["start_date"] == newest) & df["district"].isin(AREAS[:5]), "cases"] = 10
    assert incomplete_weeks(df) == [newest]


def test_a_few_areas_dropping_is_normal_noise():
    df = steady_data()
    newest = df["start_date"].max()
    df.loc[(df["start_date"] == newest) & df["district"].isin(AREAS[:4]), "cases"] = 10
    assert incomplete_weeks(df) == []


def test_small_areas_are_not_judged():
    df = steady_data(level=10)  # recent median under MIN_LEVEL
    newest = df["start_date"].max()
    df.loc[df["start_date"] == newest, "cases"] = 0
    assert incomplete_weeks(df) == []


def test_flagged_weeks_inside_the_skip_are_expected():
    df = steady_data()
    newest_weeks = sorted(df["start_date"].unique())[-RECENT_WEEKS:]
    flagged = [pd.Timestamp(week) for week in newest_weeks]
    assert weeks_outside_skip(df, flagged) == []


def test_flagged_week_before_the_skip_is_reported():
    df = steady_data()
    weeks = sorted(df["start_date"].unique())
    older = pd.Timestamp(weeks[-RECENT_WEEKS - 1])  # the week today's forecasts start from
    newest = pd.Timestamp(weeks[-1])
    assert weeks_outside_skip(df, [older, newest]) == [older]


def test_summary_lists_incomplete_weeks():
    df = steady_data()
    newest = pd.Timestamp(df["start_date"].max())
    summary = build_summary(df, [], 0, None, "abc", [newest])
    assert f"- incomplete-looking weeks: {newest.date()}" in summary
    assert "- incomplete-looking weeks: none" in build_summary(df, [], 0, None, "abc")


class ReadyReply:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.headers = body, status, {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")

    def json(self):
        return self.body


LIVE = {"dengue_rda_sha256": "3ea35dea037c", "ndcu_csv_sha256": "ffa5ee9b1e91"}


def test_live_hashes_are_read_from_ready():
    body = {"provenance": {**LIVE, "platform": "Linux"}}
    assert live_data_hashes("u", get=lambda url, timeout: ReadyReply(body)) == LIVE


def test_unreachable_or_odd_service_gives_unknown():
    def down(url, timeout):
        raise requests.ConnectionError("asleep")

    waits = []
    assert live_data_hashes("u", get=down, sleep=waits.append) is None
    assert waits == [30, 60, 120, 240, 240, 240]  # no wait after the last try
    empty = {"provenance": {**LIVE, "ndcu_csv_sha256": ""}}
    for body in [{"status": "ready"}, empty]:
        assert live_data_hashes("u", get=lambda url, timeout, b=body: ReadyReply(b)) is None


def test_sleeping_service_is_asked_again():
    replies = [ReadyReply({}, 502), ReadyReply({}, 429), ReadyReply({"provenance": LIVE})]
    waits = []
    found = live_data_hashes("u", get=lambda url, timeout: replies.pop(0), sleep=waits.append)
    assert found == LIVE
    assert waits == [30, 60]


def test_service_that_wakes_up_late_is_still_read():
    """On 28 Dec 2026 the answer came at the last of 5 tries. Two more tries leave room."""
    replies = [ReadyReply({}, 502)] * 3 + [ReadyReply({}, 429)] * 3
    replies.append(ReadyReply({"provenance": LIVE}))
    waits = []
    found = live_data_hashes("u", get=lambda url, timeout: replies.pop(0), sleep=waits.append)
    assert found == LIVE
    assert waits == [30, 60, 120, 240, 240, 240]


def test_service_that_stays_down_is_unknown():
    calls = []

    def get(url, timeout):
        calls.append(url)
        return ReadyReply({}, 503)

    assert live_data_hashes("u", get=get, sleep=lambda s: None) is None
    assert len(calls) == READY_TRIES


def test_permanent_error_is_not_retried():
    waits = []
    gone = ReadyReply({}, 404)
    assert live_data_hashes("u", get=lambda url, timeout: gone, sleep=waits.append) is None
    assert waits == []


def test_redeploy_only_when_the_live_service_has_other_data():
    new = {name: start + "0" * 52 for name, start in LIVE.items()}
    assert not needs_redeploy(new, LIVE)  # same files: nothing to do
    for name in LIVE:  # one changed file is enough to retrain
        assert needs_redeploy(new, {**LIVE, name: "aaaaaaaaaaaa"})
    assert not needs_redeploy(new, None)  # unknown: never redeploy on a guess


def test_weather_must_cover_the_whole_newest_week():
    df = good_data()
    last_day = df["end_date"].max()
    assert weather_gap(df, last_day) is None
    message = weather_gap(df, last_day - pd.Timedelta(days=1))
    assert message is not None and "weather table ends" in message


def test_summary_reports_live_data_and_redeploy():
    df = good_data()
    summary = build_summary(df, [], 0, None, "abc", None, LIVE, True)
    assert "- live service data: 3ea35dea037c, ffa5ee9b1e91" in summary
    assert "- redeploy requested: yes" in summary
    assert "- live service data: unknown" in build_summary(df, [], 0, None, "abc")


def test_weeks_from_the_reports_are_used_up_to_the_newest():
    """They are complete from the start, so a fault in the newest week must stop the redeploy."""
    df = ranked_data().assign(source="ndcu")
    newest = week_start(df, -1)
    assert weeks_outside_skip(df, [newest]) == [newest]
    assert weeks_used_today(df, [newest]) == [newest]
    assert "- weeks from NDCU reports: 20" in build_summary(df, [], 0, None, "abc")


def ranked_data(weeks: int = 20) -> pd.DataFrame:
    """Area0 always has the fewest cases and Area25 the most; every week is a little higher."""
    df = good_data(weeks)
    df["cases"] = df["district"].str.removeprefix("Area").astype(int) * 10 + df["cases"]
    return df


def week_start(df: pd.DataFrame, position: int) -> pd.Timestamp:
    return sorted(df["start_date"].unique())[position]


def test_normal_weeks_are_neither_mixed_up_nor_copied():
    df = ranked_data()
    assert mixed_up_weeks(df) == []
    assert copied_weeks(df) == []


def test_week_with_cases_in_the_wrong_areas_is_flagged():
    df = ranked_data()
    bad = week_start(df, 10)
    rows = df["start_date"] == bad
    df.loc[rows, "cases"] = df.loc[rows, "cases"].to_numpy()[::-1]  # highest count to lowest area
    assert validate(df) == []  # every single number is still valid
    assert mixed_up_weeks(df) == [bad]  # and the good week after it is not blamed


def test_big_outbreak_in_every_area_is_not_mixed_up():
    df = ranked_data()
    rows = df["start_date"] >= week_start(df, 10)
    df.loc[rows, "cases"] *= 5
    assert mixed_up_weeks(df) == []


def test_exact_copy_of_the_week_before_is_flagged():
    df = ranked_data()
    bad = week_start(df, 10)
    rows = df["start_date"] == bad
    df.loc[rows, "cases"] -= 1  # each week is 1 higher, so this repeats the week before
    assert copied_weeks(df) == [bad]


def test_one_different_area_is_not_a_copy():
    df = ranked_data()
    rows = df["start_date"] == week_start(df, 10)
    df.loc[rows, "cases"] -= 1
    df.loc[rows & (df["district"] == "Area3"), "cases"] += 1
    assert copied_weeks(df) == []


def test_only_weeks_read_by_todays_forecast_count_as_used():
    df = ranked_data()
    newest_trusted = -RECENT_WEEKS - 1
    first_used = week_start(df, newest_trusted - MAX_LAG)
    last_used = week_start(df, newest_trusted)
    too_old = week_start(df, newest_trusted - MAX_LAG - 1)
    skipped = week_start(df, -RECENT_WEEKS)
    flagged = [too_old, first_used, last_used, skipped]
    assert weeks_used_today(df, flagged) == [first_used, last_used]


def test_summary_lists_mixed_up_and_copied_weeks():
    df = ranked_data()
    first, second = week_start(df, 5), week_start(df, 6)
    summary = build_summary(df, [], 0, None, "abc", mixed_up=[first], copied=[second])
    assert f"wrong areas): {first.date()}" in summary
    assert f"week before): {second.date()}" in summary
