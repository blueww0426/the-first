"""Compare nested residual signals and a fixed, cost-aware execution rule."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import prepare_market, simulate, summarize
from .data import load_panel
from .experiment import fingerprint, paired_intervals, period_attribution, rank_ic
from .signals import RESIDUAL_COLUMNS, fit_variants, make_signals

LINEAR_MODELS = ("raw", "peers", "market_industry", "market_industry_peer", "residual_peer")
NONLINEAR_MODELS = ("raw", "market_industry", "residual_peer")
MODELS = {f"{signal}_state": (signal, True, False) for signal in LINEAR_MODELS}
MODELS.update({f"{signal}_spline": (signal, True, False) for signal in NONLINEAR_MODELS})
TEST_PAIRS = [
    ("market_industry_state", "raw_state"),
    ("peers_state", "raw_state"),
    ("market_industry_peer_state", "market_industry_state"),
    ("residual_peer_state", "market_industry_state"),
    ("residual_peer_state", "market_industry_peer_state"),
    ("residual_peer_state", "raw_state"),
    ("raw_spline", "raw_state"),
    ("market_industry_spline", "market_industry_state"),
    ("residual_peer_spline", "residual_peer_state"),
    ("residual_peer_spline", "raw_spline"),
    ("residual_peer_spline", "market_industry_spline"),
]
COST_SCENARIOS = {
    "gross": (0, 0, 0.0),
    "base": (10, 5, 0.0),
    "high": (20, 10, 0.0),
    "base_band": (10, 5, 0.20),
    "high_band": (20, 10, 0.20),
}


def formation_diagnostics(scores):
    """Compare the five-day fitted values observed after the trailing fit."""
    rows = []
    for year, cohort in [("all", scores), *scores.groupby(scores["date"].dt.year)]:
        for column in ("sector_return", "peer_return", *RESIDUAL_COLUMNS):
            error = cohort["raw_return"] - cohort[column]
            weekly_mae = error.abs().groupby(cohort["date"]).mean()
            rows.append({
                "period": year, "comparison": column, "stock_weeks": len(cohort),
                "weeks": len(weekly_mae), "mean_weekly_mae": weekly_mae.mean(),
                "pooled_rmse": np.sqrt(error.pow(2).mean()),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--delist-events", type=Path)
    parser.add_argument("--test-start", type=pd.Timestamp, default=pd.Timestamp("2024-01-01"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    events = pd.read_csv(args.delist_events, parse_dates=["date"]) if args.delist_events else None
    features = make_signals(panel, residual_models=True)
    print(f"shared features: {len(features):,} stock-weeks", flush=True)
    scores, audit = fit_variants(
        features, args.test_start, MODELS,
        nonlinear_models={f"{signal}_spline" for signal in NONLINEAR_MODELS},
    )
    market = prepare_market(panel, events)
    diagnostics = rank_ic(scores, MODELS)
    ic_mean = diagnostics.groupby("model")["rank_ic"].mean().rename("mean_rank_ic")
    costs = []
    intervals = []
    annual = []
    for scenario, (side_bps, sell_extra, band) in COST_SCENARIOS.items():
        ledger = simulate(
            panel, scores, side_bps, sell_extra, models=MODELS, market=market, rebalance_band=band,
        )
        costs.append(summarize(ledger).merge(ic_mean, on="model", how="left").assign(
            scenario=scenario, side_bps=side_bps, sell_extra_bps=sell_extra, no_trade_band=band,
        ))
        if scenario not in ("base", "base_band"):
            continue
        for name, slice_ in [
            ("full_replay", ledger),
            ("2024_2025", ledger.loc[ledger["date"].dt.year.isin([2024, 2025])]),
            ("2026_to_cutoff", ledger.loc[ledger["date"].dt.year.eq(2026)]),
        ]:
            if slice_["date"].nunique() < 20:
                continue
            interval = paired_intervals(slice_, pairs=[*TEST_PAIRS, ("residual_peer_state", "benchmark")])
            intervals.append(interval.assign(scenario=scenario, period=name))
        attributed = period_attribution(ledger)
        annual.append(attributed.loc[attributed["frequency"].eq("Y")].assign(scenario=scenario))
        if scenario == "base":
            start, end = ledger["date"].min(), ledger["date"].max()
    results = {
        "cost_and_execution": pd.concat(costs, ignore_index=True),
        "paired_intervals": pd.concat(intervals, ignore_index=True),
        "formation_errors": formation_diagnostics(scores),
        "annual_attribution": pd.concat(annual, ignore_index=True),
        "weekly_ic": diagnostics,
        "timing_audit": audit,
    }
    metadata = {
        "evaluation": "retrospective replay of a previously examined market interval",
        "panel_sha256": fingerprint(args.panel),
        "delist_events_sha256": fingerprint(args.delist_events),
        "valuation_start": str(start.date()), "valuation_end": str(end.date()),
        "weeks": scores["date"].nunique(), "scored": len(scores),
        "labeled": int(scores["label"].notna().sum()),
        "formation_days": 5, "estimation_days": 60, "neighbors_max": 5,
        "projection_penalty": 10.0, "prediction_penalty": 10.0, "spline_break": 0.60,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, table in results.items():
        table.to_csv(args.out / f"{filename}.csv", index=False)
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"completed: {args.out}", flush=True)


if __name__ == "__main__":
    main()
