# Data
| | |
|---|---|
| **Source** | Weekly Epidemiological Reports, Epidemiology Unit, Ministry of Health, Sri Lanka — in tidy form via the [denguedatahub](https://github.com/thiyangt/denguedatahub) R package by Thiyanga Talagala (GPL-3) |
| **Coverage** | Week 52 of 2006 → week 37 of 2026 (weekly) |
| **Areas** | 26 health areas: the 25 districts + Kalmunai (a separate regional health area) |
| **Size** | 26,753 rows · columns `year, week, start_date, end_date, district, cases` |
| **Quality checks** | 0 missing values · 0 duplicate (year, week, area) rows · two date formats in the source, unified while loading |
| **Known source faults** | 3 weeks with cases in the wrong areas (starting 2026-03-30, 2026-06-08, 2026-09-07) · 4 weeks that are exact copies of the week before (2012-01-21, 2021-12-18, 2025-02-08, 2026-06-22). `src/check_data.py` finds them; they are still in the training data |

**Weather (v1.1.0 experiment):** daily rain, mean temperature and mean humidity for each area's main town from the [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (weather data by Open-Meteo.com, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), October 2009 to two days ago, turned into weekly features. Each point was checked to lie inside Sri Lanka (the place-name lookup first put Matara in Indonesia).

**Weekly reports (since June 2026):** `src/ndcu.py` reads the case table of the [Weekly Dengue Update](https://www.dengue.health.gov.lk/weekly-report/)
of the National Dengue Control Unit, which is published about a week after the week ends. It accepts a report only when all
26 areas are found and add up to the printed total. `python -m src.ndcu_update` collects the reports in
`data/external/ndcu_weekly.csv`: one row per area and week, and the newest report wins when a week is in several.
It downloads them from [ReliefWeb](https://reliefweb.int) (UN OCHA), because the ministry's site doesn't answer
GitHub's servers. ReliefWeb doesn't have every report, so missing weeks are listed and can be added from PDF files.
`python -m src.combine_data` joins them to the history: the week of 8 June 2026 and later comes from the reports, everything
before it from denguedatahub. The report's number is used when both have a week, and a gap between the sources is an error.
Report weeks are not skipped as "still being reported", because their first count is already 99 to 100% of the later one.

The live service is built from both sources, with the table from the GitHub release `ndcu-weekly`. The published results for
2021 to 2025 use only the history, so they don't change.

**The two sources don't count the same.** In the 10 weeks from 8 June to 16 August 2026, the national totals differ by only 0.6%,
but single weeks by up to 19%: denguedatahub was mostly lower while cases rose and mostly higher while they fell. Some areas
differ more (denguedatahub has 15% fewer cases in Gampaha and 29% more in Kurunegala, without the two faulty weeks in June).
The reason isn't known. Cases in an area can therefore jump a little at the week of 8 June 2026 without a real change.

The data is **not stored in this repo**. `python -m src.download_data` (see **Run it yourself** above) downloads it:
`data/raw/srilanka_weekly_data.rda` (original) → `data/raw/dengue_weekly.csv` (tidy CSV). `python -m src.download_weather`
adds `data/external/weather_daily.csv` (26 areas x daily weather).

**Newer weather.** `python -m src.weather_update` extends the weather table: it asks Open-Meteo only for the
missing days and for the newest 14 days again, which can still be corrected. It saves nothing if an area or a day is missing.
The archive is 2 to 5 days behind, depending on the weather model, so it is ready before the dengue report of the same week.
The result is the GitHub release `weather-daily`. The Docker build downloads that file and never calls Open-Meteo, whose free
quota made the v1.6.0 deploy fail with HTTP 429. `python -m src.weather_update --published` gets the same file without adding days.

**Pinned weather snapshot.** The CI job that reproduces the published results runs `python -m src.weather_snapshot`, which
downloads a fixed copy of `weather_daily.csv` (2009-10-01 to 2026-11-28) from the GitHub release
`weather-2026-11-28` and refuses it unless its SHA-256 matches the value in `configs/config.yaml`.
It therefore always uses exactly the same weather input. Weather data: Open-Meteo, CC BY 4.0.
