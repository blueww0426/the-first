"""Regression tests for the time boundary and portfolio constraints."""

import unittest

import numpy as np
import pandas as pd

from reversal.backtest import simulate, target_weights
from reversal.data import synthetic_panel
from reversal.experiment import ARMS
from reversal.signals import fit_variants, make_signals, walk_forward


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic_panel(sessions=610, sectors=3, per_sector=8)
        cls.features = make_signals(cls.panel)
        cls.start = cls.panel["date"].drop_duplicates().iloc[400]
        cls.scores, cls.coefs = walk_forward(cls.features, cls.start)

    def test_training_excludes_unmatured_label(self):
        self.assertTrue((self.coefs.latest_training_label_end < self.coefs.date).all())
        first = self.coefs.date.iat[0]
        revised = self.features.copy()
        revised.loc[revised.label_end.ge(first), "label"] = 100
        scores, _ = walk_forward(revised, self.start)
        np.testing.assert_allclose(
            self.scores.loc[self.scores.date.eq(first), "conditional"],
            scores.loc[scores.date.eq(first), "conditional"],
        )

    def test_matched_arms_share_rows_and_training_cutoff(self):
        scores, audit = fit_variants(self.features, self.start, ARMS)
        self.assertTrue(scores[list(ARMS)].notna().all().all())
        self.assertTrue(audit.groupby("date").model.nunique().eq(6).all())
        self.assertTrue(audit.groupby("date").latest_training_label_end.nunique().eq(1).all())
        without_news = self.features.drop(columns=["news_known", "negative_news"])
        legacy, _ = walk_forward(without_news, self.start)
        np.testing.assert_allclose(scores["peers_state"], legacy["conditional"])

    def test_targets_match_sector_benchmark(self):
        names = pd.Index(["a", "b", "c", "d", "e"])
        sectors = pd.Series(["x", "x", "x", "y", "y"], index=names)
        scores = pd.Series({"a": 1, "b": -1, "d": 2})
        actual = target_weights(names, sectors, scores)
        benchmark = target_weights(names, sectors)
        np.testing.assert_allclose(actual.groupby(sectors).sum(), benchmark.groupby(sectors).sum())
        self.assertGreaterEqual(actual.min(), 0)

    def test_blocked_next_open_and_cash(self):
        panel = self.panel.copy()
        first_execution = self.scores.execution.min()
        panel.loc[panel.date.eq(first_execution), "can_buy"] = 0
        ledger = simulate(panel, self.scores)
        first = ledger.loc[ledger.date.eq(first_execution)]
        self.assertTrue(first.blocked_notional.gt(0).all())
        self.assertTrue(first.cash.eq(1).all())
        self.assertTrue(first.nav.eq(1).all())
        self.assertTrue(ledger.nav.gt(0).all())

    def test_only_verified_delisting_allows_zero_terminal_mark(self):
        execution = self.scores.execution.min()
        next_session = self.panel.loc[self.panel.date.gt(execution), "date"].min()
        ticker = self.panel.loc[
            self.panel.date.eq(execution) & self.panel.can_buy.eq(1), "ticker"
        ].iat[0]
        panel = self.panel.loc[~(self.panel.ticker.eq(ticker) & self.panel.date.ge(next_session))]
        with self.assertRaisesRegex(ValueError, "No open valuation"):
            simulate(panel, self.scores)
        events = pd.DataFrame({"ticker": [ticker], "date": [next_session]})
        ledger = simulate(panel, self.scores, delist_events=events)
        expiry = ledger.loc[ledger.date.eq(next_session)]
        self.assertTrue(expiry.delist_writeoff.gt(0).all())
        self.assertTrue(expiry.delist_tickers.eq(ticker).all())


if __name__ == "__main__":
    unittest.main()
