# Deployment

The same Docker image is deployed to **Render** (free web service, Singapore region):

| | |
|---|---|
| **Live URL** | https://dengue-early-warning-lwgf.onrender.com/docs |
| **Deploys** | Automatically on every merge to `main` (after CI passes on the PR), and when the data check finds new dengue data (below) |
| **Health check** | Render calls `GET /health` and only switches traffic to a new version that answers it |
| **Port** | Read from the `PORT` variable the platform sets (8000 locally) |
| **Free-tier limits** | 0.1 CPU, 512 MB RAM; sleeps after inactivity, so the first request can take ~50 s |

See [ROLLBACK.md](ROLLBACK.md) for how to roll back a bad deploy.

**Deployment bug I fixed:** the first cloud build froze for 16 minutes while training, although the same Dockerfile trains in seconds in CI. Small cloud containers report the host machine's CPU count, not their own small share, so scikit-learn's OpenMP started many threads that fought over a fraction of one CPU. Setting `OMP_NUM_THREADS=1` and `LOKY_MAX_CPU_COUNT=1` in the Dockerfile fixed it: the build now takes about 1.5 minutes.

**Portability:** the same image runs on any container platform with no code changes, since the port comes from `PORT`.

**Data check:** a scheduled workflow (`.github/workflows/data-check.yml`, Mondays and Thursdays 02:17 UTC) keeps the
data current without anyone. Each run:

1. collects the newest NDCU reports from ReliefWeb (`src/ndcu_update.py`) and the newest weather (`src/weather_update.py`);
2. joins the reports with a fresh copy of the history, like the build does, and checks the result: columns, dates, whole
   non-negative case numbers, no duplicates, 26 areas, no gap over 9 days, no incomplete, mixed-up or copied week in today's
   forecasts, and weather for the whole newest week;
3. if every check passed, updates the two tables in the GitHub releases `ndcu-weekly` and `weather-daily`
   (`src/publish_tables.py`);
4. asks Render to rebuild when the live service was trained on other dengue files.

A missed run needs no repair: the next one reads the newest 20 reports and every missing weather day. If a check fails,
nothing is published, the live service keeps its model and the run ends red. It also ends red when the newest reports or
weather could not be collected, or when a week has no report. ReliefWeb sometimes skips reports; then add the PDFs by hand with
`python -m src.ndcu_update report.pdf` and `python -m src.publish_tables ndcu`. If the
newest week is older than `freshness.max_data_age_weeks`, the run opens or updates a "Data source is late" GitHub issue.

**How a table is replaced:** the new file is uploaded under a second name (`ndcu_weekly.new.csv`). Only when GitHub reports
the same checksum as the local file, the two files swap names, and the old table stays as `ndcu_weekly.previous.csv`. An
upload that fails therefore never leaves the release without a table. If a run stops between the two renames, the next run
finishes the swap first. `gh release upload --clobber` would delete the old file before the upload.

**How it decides to redeploy:** the model is trained inside the Docker build, so new weeks only reach the live forecasts when
Render rebuilds. The check reads `/ready` of the live service and compares `dengue_rda_sha256` and `ndcu_csv_sha256` with the
files it just checked. If one differs, it calls a Render **deploy hook**, a private URL stored as the GitHub secret
`RENDER_DEPLOY_HOOK_URL`, never in the code. New weather alone doesn't trigger a rebuild, because without a new dengue week the
forecast week stays the same. It never redeploys on a guess. The free server may be asleep, so the check tries `/ready` 5 times
with growing waits. If it still gets no answer, the run ends **red**, because new data could have been missed.

One-time setup: Render → service → **Settings → Deploy Hook** → copy the URL → GitHub repo →
**Settings → Secrets and variables → Actions → New repository secret** named `RENDER_DEPLOY_HOOK_URL`.
Test it with **Actions → Data check → Run workflow** and tick **force_redeploy**: Render's events then
show a deploy "Triggered via Deploy Hook". With unchanged data `trained_at` in `/ready` stays the same.

**Build cache bug I fixed:** the first test of that button deployed in 52 seconds without retraining.
The data was downloaded inside a `RUN` step, and Docker reuses a cached `RUN` when its text is
unchanged, even if the file behind the URL is new. New data could have triggered a redeploy that still
served the old model. The Dockerfile now fetches the file with `ADD`, which compares the file itself:
new data rebuilds the model, and unchanged data keeps the fast cached build.

## Mobile view
![Dashboard on a 390px-wide phone screen](../reports/figures/13_dashboard_mobile.png)

## Docker image
- Base image `python:3.12-slim`, runtime packages only (`requirements.txt`), runs as a non-root user.
- Image size: ~865 MB (mostly pandas, scikit-learn, scipy and matplotlib).
- Rebuilding the image fetches the case data again and retrains the model if the file changed, which makes it the way to refresh forecasts.
- CPU threads are limited to 1 (`OMP_NUM_THREADS`, `LOKY_MAX_CPU_COUNT`) so training doesn't stall on small cloud CPUs (see **Deployment**).
