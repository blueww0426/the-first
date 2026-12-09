"""Check direction, adjustment, and split membership for discovery."""

import unittest

import numpy as np
import pandas as pd

from reversal.discover_groups import holm, measures, network_groups


class GroupDiscoveryTests(unittest.TestCase):
    def test_holm_controls_all_candidates_in_a_family(self):
        scores = pd.Series([0.03, 0.01, np.nan, 0.02])
        np.testing.assert_allclose(holm(scores), [0.04, 0.03, np.nan, 0.04])

    def test_lead_measure_controls_for_target_history_and_market(self):
        rng = np.random.default_rng(47)
        lead, own, prior, market, noise = rng.normal(size=(5, 104))
        source = lead + 3 * market
        outcome = 2 * lead + 3 * own + 2 * prior + market + 0.2 * noise
        corr, coefficient, p, count = measures(source, own, prior, outcome, market, 1)
        self.assertGreater(corr, 0.98)
        self.assertAlmostEqual(coefficient, 2, delta=0.06)
        self.assertLess(p, 0.01)
        self.assertEqual(count, 104)
        self.assertGreater(measures(source, own, prior, outcome, market, -1)[2], 0.99)

    def test_groups_form_a_disjoint_partition(self):
        rng = np.random.default_rng(11)
        weekly = pd.DataFrame(rng.normal(size=(104, 60)))
        groups = network_groups(weekly, weekly.shift(), weekly.shift(-1), weekly.mean(axis=1))
        self.assertEqual(sorted(ticker for names in groups.values() for ticker in names), list(weekly.columns))
        self.assertLessEqual(max(map(len, groups.values())), 28)
