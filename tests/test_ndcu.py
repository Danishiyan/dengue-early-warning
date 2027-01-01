"""Tests for reading the NDCU weekly report. They use the report's text, so no PDF is needed."""

import pandas as pd
import pytest

from src.ndcu import AREAS, ReportError, parse_report, read_row, week_start


def report_text(header: str = "Week 43 (19th – 25th October 2026)", **changed_rows: str) -> str:
    """A small report: every area has 10 cases in the week before and 20 in the report's week."""
    rows = {name: "1 2 10 20 300 400" for name in AREAS}
    rows["Total*"] = f"26 52 {10 * len(AREAS)}* {20 * len(AREAS)} 7800 10400"
    rows.update(changed_rows)
    table = "\n".join(f"{name} {numbers} " for name, numbers in rows.items())
    return f"{table}\nWEEKLY DENGUE UPDATE \n{header} \nGalle (5.2%), Kegalle (4.2%)"


def test_report_gives_two_weeks_for_all_areas():
    df = parse_report(report_text())
    assert df.groupby("start_date")["cases"].sum().to_dict() == {
        pd.Timestamp("2026-10-12"): 260,
        pd.Timestamp("2026-10-19"): 520,
    }
    assert df["district"].nunique() == 26


def test_area_names_match_our_data():
    names = set(parse_report(report_text())["district"])
    assert {"NuwaraEliya", "Hambanthota", "Kalmune"} <= names


def test_nil_typo_and_footnote_marks_are_read():
    assert read_row("Vavuniya Nil Ni 4* 10 28 94", "Vavuniya") == [0, 0, 4, 10, 28, 94]


def test_galle_is_not_read_from_kegalle():
    text = "Kegalle 13 15 34 59 1190 3221\nGalle 30 35 70 73 1943 5735"
    assert read_row(text, "Galle")[3] == 73


def test_wrong_number_is_refused():
    with pytest.raises(ReportError, match="add up to 521, but the printed total is 520"):
        parse_report(report_text(Colombo="1 2 10 21 300 400"))


def test_missing_number_is_refused():
    with pytest.raises(ReportError, match="Jaffna"):
        parse_report(report_text(Jaffna="1 2 10 20 300"))


@pytest.mark.parametrize(
    ("header", "monday"),
    [
        ("Week 43 (19th – 25th October 2026)", "2026-10-19"),
        ("Week 49 (30th November – 06th December 2026)", "2026-11-30"),
        ("Week 51 (14 - 20 December 2026)", "2026-12-14"),
        ("Week 53 (28th December 2026 – 03rd January 2027)", "2026-12-28"),
    ],
)
def test_week_start_is_the_monday(header, monday):
    assert week_start(header) == pd.Timestamp(monday)


def test_date_that_is_not_a_sunday_is_refused():
    with pytest.raises(ReportError, match="Sunday"):
        week_start("Week 43 (19th – 26th October 2026)")
