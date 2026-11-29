# Rollback

## When to roll back
The deployed API is serving wrong forecasts, errors, or won't start, and the fix isn't immediate.

## Option A (fast): redeploy a previous build
1. Render Dashboard → the service → **Deploys**.
2. Pick the previous successful deploy → **Rollback** → "Rollback to this deploy".
3. This reuses that build (same model files) rather than retraining.
4. The free plan keeps only the 2 most recent previous deploys, so this only reaches recently.
5. Rolling back turns auto-deploy off. After fixing the issue, re-enable it in the service settings.

## Option B (older versions, or when a code fix is needed)
1. `git revert` the merge commit on `main`, in a PR (never force-push or rewrite `main`).
2. Merging that PR triggers a normal Render deploy, which **retrains** the model from today's data
   (numbers may differ slightly from the original release, since the data has moved on).

## Verify after rollback
- `GET /health` → `{"status": "ok"}`
- `GET /ready` → `provenance.code_commit` matches the commit you rolled back to
- `GET /forecast/Colombo` → a sane forecast, no error
- `GET /openapi.json` → `info.version` matches the expected release

## Record it
- Add a line under `CHANGELOG.md`'s `[Unreleased]` section describing the rollback.
- Open a GitHub issue describing what went wrong, so the root cause isn't lost.
