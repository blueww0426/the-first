"""Tests for class formation, conditional edges and cross-industry targets."""

import unittest

import numpy as np
import pandas as pd

from reversal.backtest import target_weights
from reversal.conditional_transmission import edge_filters
from reversal.group_rotation import fit_group, groups_for_period


class GroupRotationTests(unittest.TestCase):
    def test_placebo_preserves_group_sizes_and_disjoint_membership(self):
        rng = np.random.default_rng(15)
        traits = pd.DataFrame(rng.normal(size=(69, 5)))
        industries = pd.Series(["large"] * 60 + ["small"] * 9)
        grouped = groups_for_period(traits, industries, pd.Timestamp("2024-01-04"))
        actual, placebo = grouped["fine"], grouped["shuffled"]
        self.assertEqual({k: len(v) for k, v in actual.items()}, {k: len(v) for k, v in placebo.items()})
        for family in (actual, placebo):
            members = [number for group in family.values() for number in group]
            self.assertEqual(sorted(members), list(traits.index))

    def test_edge_detects_conditional_leader_on_frozen_training_window(self):
        rng = np.random.default_rng(23)
        date = pd.date_range("2020-01-03", periods=122, freq="W-FRI")
        source = pd.DataFrame(rng.standard_normal((122, 3)), columns=["A", "B", "C"], index=date)
        source["C"] = 2 * source["B"] + 0.1 * source["C"]
        market = pd.Series(rng.standard_normal(122), index=date)
        response = pd.DataFrame({"B": 0.7 * source["A"] + 0.5 * source["B"]}, index=date)
        mature, signal = date[1:110], date[112]
        first = fit_group(source, "B", market, response, signal, mature)
        response.loc[date[110]:, "B"] = 1e8
        second = fit_group(source, "B", market, response, signal, mature)
        self.assertEqual(first, second)
        distinct = {x["source"]: x for x in first[2]}
        self.assertGreater(distinct["A"]["partial_lead_corr"], 0.9)
        self.assertGreater(distinct["C"]["same_week_corr"], 0.9)

    def test_rotation_allows_active_industry_weights(self):
        index = pd.Index(["a", "b", "c", "d"])
        sector = pd.Series(["A", "A", "B", "B"], index=index)
        scores = pd.Series([1, 1, -1, -1], index=index)
        np.testing.assert_allclose(target_weights(index, sector, scores), 0.25)
        weights = target_weights(index, None, scores)
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertGreater(weights[["a", "b"]].sum(), 0.5)

    def test_source_shock_requires_an_unusual_move_after_market_controls(self):
        rng = np.random.default_rng(56)
        controls = rng.normal(size=(104, 3))
        shock = rng.normal(size=104)
        peers = (5 * controls[:, 2] + shock)[:, None]
        label = shock + rng.normal(scale=0.05, size=104)
        current = np.array([0, 0, 4])
        calm_forecast, calm_counts = edge_filters(controls, label, current, peers, np.array([20.0]), 0.0)
        _, shock_counts = edge_filters(controls, label, current, peers, np.array([26.0]), 0.0)
        self.assertEqual(calm_counts, {"stable_links": 1, "event_links": 0, "stable_event_links": 0})
        self.assertEqual(calm_forecast["event"], 0)
        self.assertEqual(shock_counts["stable_event_links"], 1)

    def test_shock_with_reversed_training_sign_fails_stability_filter(self):
        rng = np.random.default_rng(19)
        controls = rng.normal(size=(104, 3))
        source = rng.normal(size=104)
        label = source * np.repeat([1, -1], 52)
        _, counts = edge_filters(controls, label, np.zeros(3), source[:, None], np.array([7]), 0)
        self.assertEqual(counts, {"stable_links": 0, "event_links": 1, "stable_event_links": 0})
