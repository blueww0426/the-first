"""Regression checks for matched EPS forecasts and reporting-date availability."""

from io import StringIO
import unittest

import pandas as pd

from reversal.revisions import daily_revisions, normalized_reports


class RevisionTest(unittest.TestCase):
    def test_csmar_requires_platform_publication_and_defers_to_next_session(self):
        source = StringIO(
            "Stkcd,Rptdt,Fenddt,Brokern,Feps,DeclareDate,available_date\n"
            "000001,2024-01-01,2024-12-31,broker,1.5,2024-01-02,2024-01-02\n"
            "000001,2024-01-03,2024-12-31,broker,1.1,2024-01-05,2024-01-04\n"
            "000001,2024-01-08,2024-12-31,broker,0.9,,2024-01-08\n"
        )
        simplified = normalized_reports(source, {"000001": "CN:SZSE:000001"})
        self.assertEqual(simplified.report_date.dt.strftime("%Y-%m-%d").tolist(),
                         ["2024-01-02", "2024-01-05"])
        daily = daily_revisions(simplified, pd.bdate_range("2024-01-01", "2024-01-12"))
        self.assertEqual(daily.date.min(), pd.Timestamp("2024-01-08"))
        self.assertEqual(daily.iloc[0].earnings_revision, -1)

    def test_comparable_annual_forecasts_use_next_session(self):
        row = {"ticker": "CN:SSE:600000", "institution": "broker", "fiscal_year": 2024}
        reports = pd.DataFrame([
            row | {"report_date": "2024-01-02", "eps": 1.3},
            row | {"report_date": "2024-01-04", "eps": 1.1, "fiscal_year": 2025},
            row | {"report_date": "2024-01-05", "eps": 1.0},
            row | {"report_date": "2024-01-09", "eps": 0.7, "institution": "new_broker"},
        ])
        reports["report_date"] = pd.to_datetime(reports["report_date"])
        days = pd.bdate_range("2024-01-01", "2024-01-11")
        result = daily_revisions(reports, days).set_index("date")
        self.assertEqual(result.index.min(), pd.Timestamp("2024-01-08"))
        self.assertEqual(result.loc["2024-01-08", "earnings_revision"], -1)
        self.assertEqual(result.loc["2024-01-09", "earnings_revision"], 0)
        self.assertEqual(result.loc["2024-01-10", "earnings_revision"], 0)
