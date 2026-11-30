# Data
| | |
|---|---|
| **Source** | Weekly Epidemiological Reports, Epidemiology Unit, Ministry of Health, Sri Lanka — in tidy form via the [denguedatahub](https://github.com/thiyangt/denguedatahub) R package by Thiyanga Talagala (GPL-3) |
| **Coverage** | Week 52 of 2006 → week 37 of 2026 (weekly) |
| **Areas** | 26 health areas: the 25 districts + Kalmunai (a separate regional health area) |
| **Size** | 26,753 rows · columns `year, week, start_date, end_date, district, cases` |
| **Quality checks** | 0 missing values · 0 duplicate (year, week, area) rows · two date formats in the source, unified while loading |

**Weather (v1.1.0 experiment):** daily rain, mean temperature and mean humidity for each area's main town from the [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (weather data by Open-Meteo.com, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), October 2009 to two days ago, turned into weekly features. Each point was checked to lie inside Sri Lanka (the place-name lookup first put Matara in Indonesia).

The data is **not stored in this repo**. `python -m src.download_data` (see **Run it yourself** above) downloads it:
`data/raw/srilanka_weekly_data.rda` (original) → `data/raw/dengue_weekly.csv` (tidy CSV). `python -m src.download_weather`
adds `data/external/weather_daily.csv` (26 areas x daily weather).
