import pandas as pd
import pytest

from src.source_audit import normalise_release, publication_lag, release_list, tail_revisions


def weeks(*starts):
    return pd.DataFrame({"start_date": pd.to_datetime(list(starts)), "cases": 1})


def test_lag_is_release_date_minus_newest_week():
    vintages = {
        pd.Timestamp("2026-11-08"): weeks("2026-08-31", "2026-09-07"),
        pd.Timestamp("2026-06-21"): weeks("2026-05-04", "2026-05-11"),
    }
    result = publication_lag(vintages)

    assert list(result["published"]) == [pd.Timestamp("2026-06-21"), pd.Timestamp("2026-11-08")]
    assert list(result["newest_week"]) == [pd.Timestamp("2026-05-11"), pd.Timestamp("2026-09-07")]
    assert list(result["lag_days"]) == [41, 62]


def test_empty_input_fails():
    with pytest.raises(ValueError, match="No vintages"):
        publication_lag({})


def test_vintage_without_rows_fails():
    with pytest.raises(ValueError, match="no start_date"):
        publication_lag({pd.Timestamp("2026-01-01"): weeks()})


def test_week_after_release_date_fails():
    # A release cannot contain a week that starts after it was published.
    with pytest.raises(ValueError, match="after its release"):
        publication_lag({pd.Timestamp("2026-01-01"): weeks("2026-02-01")})


def area_weeks(rows):
    """rows: (district, start_date, cases) tuples."""
    df = pd.DataFrame(rows, columns=["district", "start_date", "cases"])
    df["start_date"] = pd.to_datetime(df["start_date"])
    return df


def test_tail_revisions_counts_changed_area_weeks_in_the_tail_only():
    old = area_weeks(
        [
            ("A", "2026-01-05", 50),  # outside the 1-week tail: its change is ignored
            ("A", "2026-01-12", 10),  # tail: later revised 10 -> 40
            ("B", "2026-01-12", 20),  # tail: unchanged
        ]
    )
    latest = area_weeks([("A", "2026-01-05", 99), ("A", "2026-01-12", 40), ("B", "2026-01-12", 20)])
    result = tail_revisions(
        {pd.Timestamp("2026-02-01"): old, pd.Timestamp("2026-03-01"): latest}, tail_weeks=1
    )

    row = result.iloc[0]
    assert row["area_weeks_compared"] == 2
    assert row["area_weeks_changed"] == 1
    assert (row["cases_then"], row["cases_latest"]) == (30.0, 60.0)


def test_tail_revisions_skips_areas_missing_from_the_latest_release():
    old = area_weeks([("A", "2026-01-12", 10), ("Renamed", "2026-01-12", 5)])
    latest = area_weeks([("A", "2026-01-12", 10)])
    result = tail_revisions({pd.Timestamp("2026-02-01"): old, pd.Timestamp("2026-03-01"): latest})

    assert result.iloc[0]["area_weeks_compared"] == 1
    assert result.iloc[0]["area_weeks_changed"] == 0


@pytest.mark.parametrize("count,tail", [(1, 4), (2, 0)])
def test_tail_revisions_rejects_bad_input(count, tail):
    one = area_weeks([("A", "2026-01-12", 10)])
    vintages = {pd.Timestamp(f"2026-0{i + 1}-01"): one for i in range(count)}
    with pytest.raises(ValueError):
        tail_revisions(vintages, tail_weeks=tail)


def test_normalise_release_handles_old_column_names():
    raw = pd.DataFrame(
        {
            "year": [2020, 2020],
            "start.date": ["2020-01-04", "2020-01-11"],
            "district": ["Colombo", "Colombo"],
            "count": ["12", None],  # a blank count stays NaN (it may be filled in later)
        }
    )
    result = normalise_release(raw)

    assert list(result.columns) == ["district", "start_date", "cases"]
    assert result["cases"].iloc[0] == 12.0 and pd.isna(result["cases"].iloc[1])
    assert result["start_date"].iloc[0] == pd.Timestamp("2020-01-04")


def test_normalise_release_rejects_a_table_without_cases():
    with pytest.raises(ValueError, match="missing columns"):
        normalise_release(pd.DataFrame({"district": ["A"], "start.date": ["2020-01-04"]}))


def test_release_list_sorts_commits_oldest_first():
    commits = [
        {"sha": "new", "commit": {"committer": {"date": "2026-11-08T10:00:00Z"}}},
        {"sha": "old", "commit": {"committer": {"date": "2024-09-03T08:00:00Z"}}},
    ]
    assert release_list(commits) == [
        (pd.Timestamp("2024-09-03 08:00"), "old"),
        (pd.Timestamp("2026-11-08 10:00"), "new"),
    ]


def test_blank_count_filled_in_later_counts_as_a_revision():
    old = area_weeks([("A", "2026-01-12", None), ("B", "2026-01-12", None)])
    latest = area_weeks([("A", "2026-01-12", 25), ("B", "2026-01-12", None)])
    row = tail_revisions(
        {pd.Timestamp("2026-02-01"): old, pd.Timestamp("2026-03-01"): latest}
    ).iloc[0]

    assert row["area_weeks_blank_then"] == 2
    assert row["area_weeks_changed"] == 1  # A was filled in; B is still blank, so unchanged


def test_lag_ignores_weeks_that_only_have_blank_counts():
    data = area_weeks([("A", "2026-01-05", 10), ("A", "2026-01-12", None)])
    result = publication_lag({pd.Timestamp("2026-02-01"): data})
    assert result["newest_week"].iloc[0] == pd.Timestamp("2026-01-05")
