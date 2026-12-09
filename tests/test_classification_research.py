"""Tests for comparable class sizes and chronology of each classification view."""

import unittest

import numpy as np
import pandas as pd

from reversal.classification_research import research_views
from reversal.group_rotation import groups_for_period


class ClassificationResearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(921)
        dates = pd.bdate_range("2022-01-03", periods=150)
        names = [str(i) for i in range(60)]
        self.daily = pd.DataFrame(rng.normal(0, 0.01, (150, 60)), index=dates, columns=names)
        self.turn = pd.DataFrame(rng.uniform(0, 0.1, (150, 60)), index=dates, columns=names)
        self.traits = pd.DataFrame(rng.normal(size=(60, 5)), index=names, columns=[
            "log_cap", "turnover", "beta", "residual_vol", "recent_return",
        ]).abs()

    def test_all_view_algorithms_match_the_previous_split_sizes(self):
        views = research_views()(self.traits, self.daily, None, self.turn, 140)
        groups = groups_for_period(
            self.traits, pd.Series("industry", index=self.traits.index), self.daily.index[140], views,
        )
        target = sorted(map(len, groups["fine"].values()))
        for name in views:
            self.assertEqual(sorted(map(len, groups[name].values())), target)
            self.assertEqual(sorted(n for group in groups[name].values() for n in group),
                             sorted(self.traits.index))

    def test_shock_features_ignore_values_on_and_after_freeze_date(self):
        changed_daily, changed_turn = self.daily.copy(), self.turn.copy()
        changed_daily.iloc[140:] *= 100
        changed_turn.iloc[140:] *= 100
        first = research_views()(self.traits, self.daily, None, self.turn, 140)
        second = research_views()(self.traits, changed_daily, None, changed_turn, 140)
        self.assertEqual(first["shock_same"][0].shape[1] * 2, first["shock_response"][0].shape[1])
        for view in first:
            pd.testing.assert_frame_equal(first[view][0], second[view][0])
