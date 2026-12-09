"""Checks for direction, placebo controls and point-in-time feature construction."""

import unittest

import numpy as np
import pandas as pd

from reversal.data import synthetic_panel
from reversal.lead_lag import make_lead_lag_features, neighbor_sets


class LeadLagTests(unittest.TestCase):
    def test_lagged_correlation_selects_leading_source_over_contemporary_copy(self):
        rng = np.random.default_rng(50)
        leading = rng.normal(0, 1, 1000)
        target = np.r_[0, leading[:-1]] + rng.normal(0, 0.1, len(leading))
        same_day_twin = target + rng.normal(0, 0.5, len(target))
        x = np.column_stack([leading, target, same_day_twin, rng.normal(size=len(target))])
        symmetric, directed, placebo = neighbor_sets(x, np.arange(4), rng, k=1)
        self.assertEqual(symmetric[1, 0], 2)
        self.assertEqual(directed[1, 0], 0)
        self.assertTrue((placebo[:, 0] != np.arange(4)).all())

    def test_future_close_changes_do_not_change_signal_day_graph_or_shock(self):
        panel = synthetic_panel(sessions=165, sectors=2, per_sector=7)
        first = make_lead_lag_features(panel)
        day = first.date.min()
        changed = panel.copy()
        changed.loc[changed.date.gt(day), "close"] *= 1.1
        second = make_lead_lag_features(changed)
        columns = ["ticker", "own_day", "directed_shock", "symmetric_shock", "placebo_shock", "label_5"]
        pd.testing.assert_frame_equal(
            first.loc[first.date.eq(day), columns].reset_index(drop=True),
            second.loc[second.date.eq(day), columns].reset_index(drop=True),
        )
        self.assertTrue((first.label_end > first.execution).all())
