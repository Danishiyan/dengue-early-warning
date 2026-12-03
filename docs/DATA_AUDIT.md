# Data source audit: how fresh is the dengue data when it reaches us?

Written 3 Dec 2026. Research only: nothing here changes the served models, the API or `main`.
Branch `research/source-audit`.

## Question

The API skips the newest four reporting weeks because "recent counts are still being
reported" (`data.recent_weeks: 4`), and the v1.7 alert backtest assumed data is usable
28 days after a week starts. Neither assumption had been measured. Two questions:

1. **Publication lag:** how old is the newest week in each release when it is published?
2. **Revisions:** are a release's newest weeks corrected in later releases?

## Method

The project downloads one file from the
[denguedatahub](https://github.com/thiyangt/denguedatahub) repository:
`data/srilanka_weekly_data.rda`. Every git commit of that file is a **vintage**: the data
exactly as anyone downloading it that day saw it. The commit time stands in for the
release date.

```bash
python -m src.audit_source --output-dir /tmp/source-audit-YYYYMMDD
```

- One call to GitHub's public REST API lists the file's commits; each version is
  downloaded from `raw.githubusercontent.com`. No token is needed.
- `publication_lag`: release time minus the start of the newest week that has a count.
- `tail_revisions`: for each release since 2024, compare each area's count in its last
  four weeks with the latest release. Only area-weeks present in both are compared.
  A blank count that is later filled in counts as a revision; blank-and-still-blank does not.
- Code: `src/source_audit.py` (tested functions), `src/audit_source.py` (command line),
  `tests/test_source_audit.py` (13 tests).

The same command was run on two machines (Linux cloud workspace and the owner's Mac) on
3 Dec 2026 with identical results.

## Results

22 readable releases (one 2025 commit holds a broken file and is skipped with a warning).

### Publication lag, releases since 2024

| Release | Newest week | Lag (days) |
|---|---|---:|
| 2024-09-03 | 2024-07-13 | 52 |
| 2024-09-15 | 2024-07-27 | 50 |
| 2024-09-21 | 2024-07-27 | 56 |
| 2025-02-13 | 2024-11-30 | 75 |
| 2025-06-01 | 2024-12-14 → 2025-03-01 (three commits that day) | 169 → 92 |
| 2025-06-25 | 2025-03-01 | 116 |
| 2026-05-02 10:46 | 2025-03-01 | **427** (an older file was re-published) |
| 2026-05-02 11:10 | 2025-12-13 | 140 |
| 2026-06-21 | 2026-05-11 | 41 |
| 2026-11-07 / 08 | 2026-09-07 | 61 / 62 |

**Since 2024: 41–427 days, median 75.** Excluding the one re-published old file, the
largest lag is 169 days. Releases arrive irregularly, months apart.

### Revisions of the newest four weeks

| | Since 2024 |
|---|---:|
| Area-weeks compared | 1,428 |
| Changed in the latest release | **8** |
| Of those, blank when published and filled in later | **8** |
| Published numbers later revised | **0** |

The source almost never goes back to its newest weeks. All eight changes are blanks in the
Feb 2025 release that were filled in later (3,053 → 3,084 cases in that tail).

### But the newest weeks of the current release look incomplete

| Area | Week of 10 Aug 2026 | 17 Aug | 24 Aug | 31 Aug | 7 Sep |
|---|---:|---:|---:|---:|---:|
| Colombo | 584 | 466 | 200 | 186 | 11 |
| Gampaha | 567 | 48 | 119 | 86 | 15 |
| Kandy | 288 | 10 | 14 | 8 | 15 |

A 90% fall in one week is not epidemiology. As an independent, rough check, the National
Dengue Control Unit reported 10,157 cases for August 2026 (The Morning, 1 Sep 2026), while
the weeks starting 3–24 August in the data sum to 8,382. Weekly and monthly boundaries
differ, so this is a sanity check, not an exact reconciliation.

## What this means

1. **The four-week skip is justified for the current release**, but for a different reason
   than assumed: the newest weeks look incomplete *when published*, and the source does not
   correct them later.
2. **Undercounted weeks can become permanent.** If the next release keeps them as they are,
   they enter future training data as if they were complete. Nothing guards against this yet.
3. **Publication lag, not the four-week rule, is what blocks early warning.** With a median
   lag of 75 days, every 1-, 2- or 4-week forecast targets a week that has already passed
   when the data arrives. The v1.7 alert diagnostic assumed only 28 days, so it understated
   the problem. The live app is a forecasting research demo, not an operational
   early-warning system.

## Limitations

- Commit time is a proxy for release time; the maintainer may have prepared data earlier.
- The R package repackages Ministry of Health reports. Revisions could happen upstream,
  before packaging; this audit only sees what the package published.
- 2023 releases were rebuilt with shifted week dates, so revisions are only compared from 2024.
- The NDCU comparison uses a news report of a monthly total, not the official weekly file.

## Next steps (not done here)

- **Data guard** in the weekly data-check workflow: compare each new download with the
  previous one and flag implausible drops in the newest weeks before training.
- **Faster source:** operational early warning needs a feed with days, not months, of lag
  (for example NDCU or Epidemiology Unit weekly reports).
- Re-run this audit after each new release and record the result here.
