"""Checks for residual signal construction and its estimation boundary."""

import unittest

import numpy as np

from reversal.data import synthetic_panel
from reversal.signals import RESIDUAL_COLUMNS, make_signals, regularized_fitted_return, residual_correlation


class PeerResearchTests(unittest.TestCase):
    def test_projection_carries_fixed_history_intercept_into_formation(self):
        design = np.linspace(-1, 1, 60)[:, None]
        response = 0.005 + 0.02 * design[:, 0]
        actual = regularized_fitted_return(design, np.zeros((5, 1)), response)
        self.assertAlmostEqual(actual, 0.025)

    def test_residual_similarity_does_not_retain_shared_market_correlation(self):
        rng = np.random.default_rng(11)
        common = rng.normal(size=(1000, 1))
        shocks = rng.normal(scale=0.5, size=(1000, 15))
        history = 3 * common + shocks
        raw = np.corrcoef(history, rowvar=False)
        residual = residual_correlation(history, np.broadcast_to(common, history.shape))
        off_diagonal = ~np.eye(history.shape[1], dtype=bool)
        self.assertGreater(raw[off_diagonal].mean(), 0.9)
        self.assertLess(np.abs(residual[off_diagonal]).mean(), 0.2)

    def test_common_signal_date_support_and_complete_residuals(self):
        panel = synthetic_panel(sessions=140, sectors=2, per_sector=6)
        original = make_signals(panel)
        enhanced = make_signals(panel, residual_models=True)
        self.assertTrue(enhanced[list(RESIDUAL_COLUMNS)].notna().all().all())
        self.assertTrue((enhanced["execution"] > enhanced["date"]).all())
        self.assertTrue(enhanced.set_index(["date", "ticker"]).index.isin(
            original.set_index(["date", "ticker"]).index,
        ).all())
