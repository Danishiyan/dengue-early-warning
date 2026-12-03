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
