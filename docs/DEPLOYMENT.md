# Deployment

The same Docker image is deployed to **Render** (free web service, Singapore region):

| | |
|---|---|
| **Live URL** | https://dengue-early-warning-lwgf.onrender.com/docs |
| **Deploys** | Automatically on every merge to `main` (after CI passes on the PR), and when the weekly data check finds new source data (below) |
| **Health check** | Render calls `GET /health` and only switches traffic to a new version that answers it |
| **Port** | Read from the `PORT` variable the platform sets (8000 locally) |
| **Free-tier limits** | 0.1 CPU, 512 MB RAM; sleeps after inactivity, so the first request can take ~50 s |

See [ROLLBACK.md](ROLLBACK.md) for how to roll back a bad deploy.

**Deployment bug I fixed:** the first cloud build froze for 16 minutes while training, although the same Dockerfile trains in seconds in CI. Small cloud containers report the host machine's CPU count, not their own small share, so scikit-learn's OpenMP started many threads that fought over a fraction of one CPU. Setting `OMP_NUM_THREADS=1` and `LOKY_MAX_CPU_COUNT=1` in the Dockerfile fixed it: the build now takes about 1.5 minutes.

**Portability:** the same image runs on any container platform with no code changes, since the port comes from `PORT`.

**Data check:** a weekly scheduled workflow (`.github/workflows/data-check.yml`, Mondays 02:17 UTC) re-downloads the
raw data to a temp folder, validates it (columns, dates, non-negative integer cases, no duplicates, 26 areas, no
reporting gap over 9 days) and fails CI if anything is wrong; if the newest week is older than
`freshness.max_data_age_weeks`, it opens or updates a "Data source is late" GitHub issue instead. Scheduled workflows
only run from the default branch, so this runs every Monday from main.

**Automatic refresh when new data arrives:** the model is trained inside the Docker build, so new
weeks only reach the live forecasts when Render rebuilds. The same weekly check therefore also reads
the live service's `/ready` provenance and compares its `dengue_rda_sha256` with the hash of the file
it just downloaded. If they differ **and every check passed**, it calls a Render **deploy hook**, a
private URL stored as the GitHub secret `RENDER_DEPLOY_HOOK_URL`, never in the code. Render rebuilds:
it downloads the new data, retrains and switches over only after `/health` answers. It never
redeploys on a guess: if the service can't be reached or a check fails, nothing is triggered. The free
server may be asleep, so the check tries `/ready` 5 times with growing waits. If it still gets no
answer, the run ends **red**, because new data could have been missed. If the
newest dengue week starts after the weather snapshot ends (`weather.snapshot.end`), the check fails
and asks for a snapshot refresh first, so the model is never retrained without weather.

One-time setup: Render → service → **Settings → Deploy Hook** → copy the URL → GitHub repo →
**Settings → Secrets and variables → Actions → New repository secret** named `RENDER_DEPLOY_HOOK_URL`.
Test it with **Actions → Data check → Run workflow** and tick **force_redeploy**: Render rebuilds with
unchanged data, and `trained_at` in `/ready` shows the new training time.

## Mobile view
![Dashboard on a 390px-wide phone screen](../reports/figures/13_dashboard_mobile.png)

## Docker image
- Base image `python:3.12-slim`, runtime packages only (`requirements.txt`), runs as a non-root user.
- Image size: ~865 MB (mostly pandas, scikit-learn, scipy and matplotlib).
- Rebuilding the image re-downloads the data and retrains the model, which makes it the way to refresh forecasts.
- CPU threads are limited to 1 (`OMP_NUM_THREADS`, `LOKY_MAX_CPU_COUNT`) so training doesn't stall on small cloud CPUs (see **Deployment**).
