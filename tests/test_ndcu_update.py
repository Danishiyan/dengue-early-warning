"""Tests for collecting the weekly reports. Nothing is downloaded."""

from io import BytesIO

import pandas as pd
import pytest

from src import ndcu_update as nu
from src.ndcu import ReportError, read_report

PDF = "https://reliefweb.int/attachments/1/Weekly-Dengue-Update-2026-Week-{}.pdf"


def feed(*urls: str) -> bytes:
    items = "".join(f'<item><enclosure url="{url}" type="application/pdf"/></item>' for url in urls)
    return f"<rss><channel>{items}</channel></rss>".encode()


def report(week: str, before: int, this_week: int) -> pd.DataFrame:
    """What read_report returns, with one area only."""
    monday = pd.Timestamp(week)
    return pd.DataFrame(
        {
            "start_date": [monday - nu.WEEK, monday],
            "district": "Colombo",
            "cases": [before, this_week],
        }
    )


def fake_get(pages: dict[str, bytes]):
    class Reply:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            if self.content is None:
                raise RuntimeError("404 error")

    return lambda url, timeout: Reply(pages.get(url))


@pytest.fixture
def fake_reports(monkeypatch):
    """Use the 'PDF' bytes as a key, so that no real PDF is needed."""
    reports = {
        b"week 49": report("2026-11-30", 95, 120),
        b"week 50": report("2026-12-07", 118, 130),
    }

    def read(pdf):
        content = pdf.read()
        if content not in reports:
            raise ReportError("no row with 6 numbers found for Jaffna")
        return reports[content]

    monkeypatch.setattr(nu, "read_report", read)


def cases(path) -> dict[str, int]:
    table = pd.read_csv(path)
    return dict(zip(table["start_date"], table["cases"], strict=True))


def test_only_weekly_reports_are_taken_from_the_feed():
    other = "https://reliefweb.int/attachments/2/Flood-Situation-Report.pdf"
    assert nu.report_links(feed(PDF.format(51), other)) == [PDF.format(51)]


def test_feed_without_reports_is_an_error():
    with pytest.raises(ValueError, match="format may have changed"):
        nu.report_links(feed())


def test_newest_report_wins_in_any_order(fake_reports, tmp_path):
    pages = {
        nu.FEED_URL: feed(PDF.format(50), PDF.format(49)),
        PDF.format(49): b"week 49",
        PDF.format(50): b"week 50",
    }
    problems = nu.update([], new=True, get=fake_get(pages), path=tmp_path / "t.csv")
    assert problems == []
    assert cases(tmp_path / "t.csv") == {"2026-11-23": 95, "2026-11-30": 118, "2026-12-07": 130}


def test_weeks_that_left_the_feed_are_kept(fake_reports, tmp_path):
    published = b"start_date,district,cases,report_week\n2026-11-23,Colombo,94,2026-11-23\n"
    pages = {
        nu.TABLE_URL: published,
        nu.FEED_URL: feed(PDF.format(50)),
        PDF.format(50): b"week 50",
    }
    assert nu.update([], new=False, get=fake_get(pages), path=tmp_path / "t.csv") == []
    assert cases(tmp_path / "t.csv") == {"2026-11-23": 94, "2026-11-30": 118, "2026-12-07": 130}


def test_missing_published_table_stops_the_run(fake_reports, tmp_path):
    pages = {nu.FEED_URL: feed(PDF.format(50)), PDF.format(50): b"week 50"}
    with pytest.raises(RuntimeError, match="404"):
        nu.update([], new=False, get=fake_get(pages), path=tmp_path / "t.csv")
    assert not (tmp_path / "t.csv").exists()


def test_bad_report_is_reported_and_the_others_are_used(fake_reports, tmp_path):
    pages = {
        nu.FEED_URL: feed(PDF.format(51), PDF.format(50)),
        PDF.format(51): b"broken",
        PDF.format(50): b"week 50",
    }
    problems = nu.update([], new=True, get=fake_get(pages), path=tmp_path / "t.csv")
    assert len(problems) == 1 and "Week-51" in problems[0] and "Jaffna" in problems[0]
    assert cases(tmp_path / "t.csv") == {"2026-11-30": 118, "2026-12-07": 130}


def test_older_bad_report_is_no_problem_when_the_next_one_repeats_its_week(fake_reports, tmp_path):
    pages = {
        nu.FEED_URL: feed(PDF.format(50), PDF.format(49)),
        PDF.format(50): b"week 50",
        PDF.format(49): b"broken",
    }
    assert nu.update([], new=True, get=fake_get(pages), path=tmp_path / "t.csv") == []
    assert cases(tmp_path / "t.csv") == {"2026-11-30": 118, "2026-12-07": 130}


def test_week_without_a_report_is_listed():
    table = nu.merge(
        [
            report(week, 1, 2).assign(report_week=pd.Timestamp(week))
            for week in ["2026-10-05", "2026-10-26"]
        ]
    )
    assert nu.missing_weeks(table) == [pd.Timestamp("2026-10-12")]


def test_file_that_is_not_a_pdf_is_refused():
    with pytest.raises(ReportError, match="not a readable PDF"):
        read_report(BytesIO(b"<html>Access denied</html>"))
