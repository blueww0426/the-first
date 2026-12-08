"""Regression checks for matched EPS forecasts and reporting-date availability."""

import unittest

import pandas as pd

from reversal.revisions import daily_revisions


class RevisionTest(unittest.TestCase):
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
