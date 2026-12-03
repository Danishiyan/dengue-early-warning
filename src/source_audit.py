"""Audit the dengue data source itself: how late does each release arrive?

The project downloads one file, srilanka_weekly_data.rda, from the denguedatahub
repository. Every git commit of that file is a "vintage": the data exactly as a user
who downloaded it that day would have seen it. Comparing vintages tells us how fresh
the data really is when it reaches us. This is research only; nothing here changes
the served models or the API. See docs/DATA_AUDIT.md.
"""

import pandas as pd


def publication_lag(vintages: dict[pd.Timestamp, pd.DataFrame]) -> pd.DataFrame:
    """Days between each release and the newest reporting week inside it.

    vintages maps the release (commit) date to that release's data, which must have a
    start_date column. Lag = release date - newest week's start date. A large lag means
    every forecast made from that release is already late.
    """
    if not vintages:
        raise ValueError("No vintages given")
    rows = []
    for published, data in vintages.items():
        if data.empty or "start_date" not in data:
            raise ValueError(f"Vintage {published} has no start_date rows")
        newest = pd.to_datetime(data["start_date"]).max()
        lag = (pd.Timestamp(published) - newest).days
        if lag < 0:
            raise ValueError(f"Vintage {published} contains weeks after its release date")
        rows.append({"published": pd.Timestamp(published), "newest_week": newest, "lag_days": lag})
    return pd.DataFrame(rows).sort_values("published").reset_index(drop=True)


def tail_revisions(vintages: dict[pd.Timestamp, pd.DataFrame], tail_weeks: int = 4) -> pd.DataFrame:
    """Were the newest weeks of each release changed by the latest release?

    For every release except the latest, take its last `tail_weeks` reporting weeks and
    compare each area's count with the latest release's count for the same area and week.
    If counts often go UP later, recent weeks are incomplete when published and the API's
    skip of recent weeks is needed. If they never change, a low count stays low forever.
    Only area-weeks present in both releases are compared (area names can differ).
    """
    if len(vintages) < 2:
        raise ValueError("Need at least two vintages to compare")
    if tail_weeks < 1:
        raise ValueError("tail_weeks must be at least 1")
    ordered = sorted(vintages)
    latest = vintages[ordered[-1]].groupby(["district", "start_date"])["cases"].sum()
    rows = []
    for published in ordered[:-1]:
        data = vintages[published]
        tail_starts = sorted(data["start_date"].unique())[-tail_weeks:]
        tail = data[data["start_date"].isin(tail_starts)]
        counts = tail.groupby(["district", "start_date"])["cases"].sum()
        both = pd.concat([counts.rename("then"), latest.rename("latest")], axis=1, join="inner")
        rows.append(
            {
                "published": pd.Timestamp(published),
                "area_weeks_compared": len(both),
                "area_weeks_changed": int((both["then"] != both["latest"]).sum()),
                "cases_then": float(both["then"].sum()),
                "cases_latest": float(both["latest"].sum()),
            }
        )
    return pd.DataFrame(rows)
