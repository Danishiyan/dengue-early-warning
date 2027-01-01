"""Read the case table from the Weekly Dengue Update of the National Dengue Control Unit (NDCU).

The report is a PDF. Page 1 has one line per health area with six numbers:

    Colombo 216 171 233 300 10424 24675
            |------| |------| |---------|
            last yr  this yr  totals so far

Of the two "this year" numbers, the first is the week before and the second is the report's own
week. Both are returned, because the week before can be corrected later.

A table read from a PDF can go wrong without an error. So a report is only accepted when all
26 areas are found and their cases add up to the total printed in the same table.

    python -m src.ndcu report.pdf
"""

import re
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
import pypdf
import pypdf.errors

# Name in the report -> name in our data. Only the spelling differs.
AREAS = {
    "Colombo": "Colombo",
    "Gampaha": "Gampaha",
    "Kalutara": "Kalutara",
    "Kandy": "Kandy",
    "Matale": "Matale",
    "Nuwara Eliya": "NuwaraEliya",
    "Galle": "Galle",
    "Hambantota": "Hambanthota",
    "Matara": "Matara",
    "Jaffna": "Jaffna",
    "Kilinochchi": "Kilinochchi",
    "Mannar": "Mannar",
    "Vavuniya": "Vavuniya",
    "Mullaitivu": "Mullaitivu",
    "Batticaloa": "Batticaloa",
    "Ampara": "Ampara",
    "Trincomalee": "Trincomalee",
    "Kalmunai": "Kalmune",
    "Kurunegala": "Kurunegala",
    "Puttalam": "Puttalam",
    "Anuradhapura": "Anuradhapura",
    "Polonnaruwa": "Polonnaruwa",
    "Badulla": "Badulla",
    "Monaragala": "Monaragala",
    "Ratnapura": "Ratnapura",
    "Kegalle": "Kegalle",
}
COLUMNS = 6
WEEK_BEFORE, THIS_WEEK = 2, 3  # positions of this year's two weekly numbers in a row


class ReportError(ValueError):
    """The report could not be read safely, so none of its numbers may be used."""


def first_page_text(pdf: Path | BytesIO) -> str:
    """Text of page 1, where the case table is."""
    try:
        return pypdf.PdfReader(pdf).pages[0].extract_text()
    except (pypdf.errors.PyPdfError, IndexError) as error:
        raise ReportError(f"not a readable PDF: {error}") from error


def read_row(text: str, name: str) -> list[int]:
    """The six numbers behind one name in the table.

    'Nil' means 0 (some reports have the typo 'Ni'), and '*' is only a footnote mark.
    """
    spaced = name.replace(" ", r"\s*")
    numbers = r"((?:\s+(?:\d+|Nil?)){%d})" % COLUMNS
    match = re.search(rf"^\s*{spaced}{numbers}\s*$", text.replace("*", " "), re.MULTILINE)
    if match is None:
        raise ReportError(f"no row with {COLUMNS} numbers found for {name}")
    return [0 if value.startswith("Ni") else int(value) for value in match.group(1).split()]


def week_start(text: str) -> pd.Timestamp:
    """Monday of the report's week, worked out from the end date in the page header.

    Headers look like 'Week 43 (19th - 25th October 2026)' or '(30th November - 06th December
    2026)'. The end date always has its month and year; the start date often doesn't.
    """
    end_date = r"(\d{1,2})\s*[a-z]{0,2}\s+([A-Z][a-z]+)\s*(20\d\d)\s*\)"  # just before the ")"
    match = re.search(r"Week\s*\d+\s*\([^)]*?" + end_date, text)
    if match is None:
        raise ReportError("no week dates found in the header")
    day, month, year = match.groups()
    end = pd.to_datetime(f"{day} {month} {year}", format="%d %B %Y", errors="coerce")
    if pd.isna(end) or end.day_name() != "Sunday":
        raise ReportError(
            f"the week should end on a Sunday, but the header says {day} {month} {year}"
        )
    return end - pd.Timedelta(days=6)


def parse_report(text: str) -> pd.DataFrame:
    """Cases per area for the report's week and the week before, one row per area and week."""
    start = week_start(text)
    rows = {name: read_row(text, name) for name in AREAS}
    total = read_row(text, "Total")

    frames = []
    for column, first_day in [
        (WEEK_BEFORE, start - pd.Timedelta(weeks=1)),
        (THIS_WEEK, start),
    ]:
        cases = {AREAS[name]: numbers[column] for name, numbers in rows.items()}
        if sum(cases.values()) != total[column]:
            raise ReportError(
                f"week of {first_day.date()}: the areas add up to {sum(cases.values())}, "
                f"but the printed total is {total[column]}"
            )
        frames.append(
            pd.DataFrame(
                {"start_date": first_day, "district": cases.keys(), "cases": cases.values()}
            )
        )
    return pd.concat(frames, ignore_index=True)


def read_report(pdf: Path | BytesIO) -> pd.DataFrame:
    """Read and check one report. Raises ReportError when anything doesn't add up."""
    return parse_report(first_page_text(pdf))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        try:
            weekly = read_report(Path(path)).groupby("start_date")["cases"].sum()
            totals = ", ".join(f"{day.date()}: {cases} cases" for day, cases in weekly.items())
            print(f"OK    {Path(path).name}  {totals}")
        except ReportError as error:
            print(f"ERROR {Path(path).name}  {error}")
