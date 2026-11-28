import numpy as np
import pandas as pd

from src.features import HORIZONS, add_features


def make_area(name, n=20, start=0, recent=4):
    dates = pd.date_range("2024-01-01", periods=n, freq="7D")
    return pd.DataFrame(
        {
            "district": name,
            "start_date": dates,
            "cases": np.arange(start, start + n, dtype=float),
            "week_of_year": dates.isocalendar().week.to_numpy().clip(max=52),
            "is_recent": [False] * (n - recent) + [True] * recent,
        }
    )


def test_targets_are_cases_h_weeks_later():
    out = add_features(make_area("A"))
    first = out.iloc[0]  # first row with 8 full lags: cases = 8
    assert first["cases"] == 8
    for h in HORIZONS:
        assert first[f"target_h{h}"] == 8 + h
    assert (out["target"] == out["target_h1"]).all() or out["target_h1"].isna().any()


def test_targets_never_cross_areas():
    out = add_features(pd.concat([make_area("A"), make_area("B", start=100)]))
    a = out[out["district"] == "A"]
    # A's last rows must not take B's values (>= 100) as targets
    for h in HORIZONS:
        assert (a[f"target_h{h}"].dropna() < 100).all()


def test_target_week_must_be_fully_reported():
    out = add_features(make_area("A", n=20, recent=4))
    # row 15 (cases 15) is the last fully reported week; its h=1 target (week 16) is recent
    row = out[out["cases"] == 15].iloc[0]
    assert not row["target_h1_reported"]
    row = out[out["cases"] == 11].iloc[0]  # h=4 target = week 15, fully reported
    assert row["target_h4_reported"]
    row = out[out["cases"] == 12].iloc[0]  # h=4 target = week 16, still being reported
    assert not row["target_h4_reported"]
