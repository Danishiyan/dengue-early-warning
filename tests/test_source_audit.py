import pandas as pd
import pytest

from src.source_audit import publication_lag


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
