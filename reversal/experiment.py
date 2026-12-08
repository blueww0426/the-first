"""Run the matched 3 × 2 experiment, chronology and robustness study."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import prepare_market, simulate, summarize
from .data import load_panel
from .signals import fit_variants, make_signals

DEVIATIONS = ("raw", "industry", "peers")
ARMS = {
    f"{source}_{'state' if state else 'simple'}": (source, state, False)
    for source in DEVIATIONS
    for state in (False, True)
}
HORIZONS = (5, 10, 20)
NEIGHBORS = (3, 5, 10)
BASE_COST = 10
SELL_EXTRA = 5
STATE_MODEL = "peers_state"


def log_returns(ledger):
    return np.log1p(ledger.pivot(index="date", columns="model", values="daily_return"))


def rank_ic(scores, models):
    rows = []
    for day, group in scores.groupby("date"):
        valid = group.dropna(subset=["label"])
        if len(valid) < 10:
            continue
        ranked = valid[[*models, "label"]].rank()
        for model, value in ranked[list(models)].corrwith(ranked["label"]).items():
            rows.append({"date": day, "model": model, "rank_ic": value})
    return pd.DataFrame(rows)


def period_attribution(ledger):
    returns = log_returns(ledger)
    rows = []
    for frequency in ("Y", "Q", "M"):
        for period, frame in returns.groupby(returns.index.to_period(frequency)):
            total = frame.sum()
            for model in total.index.drop("benchmark"):
                active = total[model] - total["benchmark"]
                rows.append({
                    "frequency": frequency, "period": str(period), "model": model,
                    "start": frame.index[0], "end": frame.index[-1], "sessions": len(frame),
                    "benchmark_return": np.expm1(total["benchmark"]),
                    "strategy_return": np.expm1(total[model]),
                    "relative_return": np.expm1(active), "active_log_return": active,
                })
    return pd.DataFrame(rows)


def paired_intervals(ledger, block=20, draws=2000, seed=601, pairs=None):
    returns = log_returns(ledger)
    if pairs is None:
        pairs = [(model, "benchmark") for model in ARMS]
        pairs += [(f"{s}_state", f"{s}_simple") for s in DEVIATIONS]
        pairs += [(STATE_MODEL, "raw_state"), (STATE_MODEL, "industry_state")]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(returns) - block + 1, size=(draws, int(np.ceil(len(returns) / block))))
    indices = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :len(returns)]
    rows = []
    for model, comparison in pairs:
        excess = (returns[model] - returns[comparison]).to_numpy()
        distribution = np.expm1(excess[indices].mean(axis=1) * 252)
        low, high = np.percentile(distribution, [2.5, 97.5])
        rows.append({
            "model": model, "comparison": comparison,
            "annualized_relative_return": np.expm1(excess.mean() * 252),
            "ci_2_5": low, "ci_97_5": high, "block_sessions": block, "draws": draws,
        })
    return pd.DataFrame(rows)


def robustness(panel, market, features, test_start, base_scores):
    dates = pd.Index(sorted(features.loc[features["label_end_20"].notna()
                                         & features["date"].ge(test_start), "date"].unique()))
    common = base_scores.loc[base_scores["date"].isin(dates)]
    dates = pd.Index(sorted(common["date"].unique()))
    evaluation_end = common["label_end"].max()
    estimates = []
    comparisons = []
    # Compare 1/2/4-week execution schedules and 5/10/20-session targets over
    # identical valuation dates. The weekly phase always starts on the first date.
    for horizon, stride in zip(HORIZONS, (1, 2, 4)):
        if horizon == 5:
            predictions = common
        else:
            prepared = features.drop(columns=["label", "label_end"]).rename(
                columns={f"label_{horizon}": "label", f"label_end_{horizon}": "label_end"},
            )
            predictions, _ = fit_variants(prepared, test_start, {STATE_MODEL: ARMS[STATE_MODEL]})
            predictions = predictions.loc[predictions["date"].isin(dates)]
        weekly_ic = rank_ic(predictions, (STATE_MODEL,))["rank_ic"].mean()
        scheduled = predictions.loc[predictions["date"].isin(dates[::stride])]
        ledger = simulate(
            panel, scheduled, market=market, models=(STATE_MODEL,), valuation_end=evaluation_end,
        )
        summary = summarize(ledger)
        summary.loc[summary["model"].eq(STATE_MODEL), "mean_weekly_rank_ic"] = weekly_ic
        estimates.append(summary.assign(
            horizon=horizon, rebalance_weeks=stride, dates_scored=len(dates),
            rebalances=scheduled["date"].nunique(),
            start=ledger["date"].min(), end=ledger["date"].max(),
        ))
    # This single-axis test holds the forecast horizon and trade window fixed.
    for k in NEIGHBORS:
        if k == 5:
            predictions = base_scores
        else:
            predictions, _ = fit_variants(features, test_start, {
                STATE_MODEL: (f"peers_{k}", True, False),
            })
        ledger = simulate(panel, predictions, market=market, models=(STATE_MODEL,))
        model_ic = rank_ic(predictions, (STATE_MODEL,))["rank_ic"].mean()
        summary = summarize(ledger)
        summary.loc[summary["model"].eq(STATE_MODEL), "mean_weekly_rank_ic"] = model_ic
        comparisons.append(summary.assign(
            neighbors_max=k,
            start=ledger["date"].min(), end=ledger["date"].max(),
        ))
    return pd.concat(estimates, ignore_index=True), pd.concat(comparisons, ignore_index=True)


def fingerprint(path):
    if path is None:
        return None
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--delist-events", type=Path)
    parser.add_argument("--test-start", type=pd.Timestamp, default=pd.Timestamp("2024-01-01"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--revision-daily", type=Path)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    events = pd.read_csv(args.delist_events, parse_dates=["date"]) if args.delist_events else None
    if args.revision_daily:
        from .revisions import attach_revisions
        panel = attach_revisions(panel, args.revision_daily)
    features = make_signals(panel, HORIZONS, NEIGHBORS)
    print(f"features: {len(features):,} rows", flush=True)
    scores, coefficients = fit_variants(features, args.test_start, ARMS)
    market = prepare_market(panel, events)
    ledger = simulate(panel, scores, market=market, models=ARMS)
    main_summary = summarize(ledger)
    ic = rank_ic(scores, ARMS)
    main_summary = main_summary.merge(
        ic.groupby("model")["rank_ic"].mean().rename("mean_rank_ic"), on="model", how="left",
    )
    tables = {
        "matched_results": main_summary,
        "paired_intervals": paired_intervals(ledger),
        "period_attribution": period_attribution(ledger),
        "weekly_ic": ic,
        "training_audit": coefficients,
        "daily_ledger": ledger,
    }
    print("matched experiment complete", flush=True)
    tables["holding_sensitivity"], tables["neighbor_sensitivity"] = robustness(
        panel, market, features, args.test_start, scores,
    )
    costs = []
    for side_bps, sell_extra in [(0, 0), (5, 5), (10, 5), (12.5, 5), (15, 5),
                                 (17.5, 5), (20, 5), (25, 5), (30, 5), (20, 10)]:
        result = summarize(simulate(
            panel, scores, side_bps, sell_extra, market=market, models=ARMS,
        ))
        costs.append(result.assign(side_bps=side_bps, sell_extra_bps=sell_extra))
    tables["cost_grid"] = pd.concat(costs, ignore_index=True)
    if args.revision_daily:
        if not features["news_known"].any() or not features["negative_news"].any():
            raise ValueError("Revision input contains no usable negative revisions and coverage")
        models = {STATE_MODEL: ARMS[STATE_MODEL], "peers_state_eps": ("peers", True, True)}
        augmented, eps_coefficients = fit_variants(features, args.test_start, models)
        eps_ledger = simulate(panel, augmented, market=market, models=models)
        eps_ic = rank_ic(augmented, models)
        tables["eps_increment"] = summarize(eps_ledger).merge(
            eps_ic.groupby("model")["rank_ic"].mean().rename("mean_rank_ic"),
            on="model", how="left",
        )
        tables["eps_paired_intervals"] = paired_intervals(eps_ledger, pairs=[
            ("peers_state_eps", STATE_MODEL), ("peers_state_eps", "benchmark"),
        ])
        tables["eps_period_attribution"] = period_attribution(eps_ledger)
        tables["eps_training_audit"] = eps_coefficients
        tables["eps_coverage"] = augmented.groupby("date")[["news_known", "negative_news"]].mean().reset_index()
    metadata = {
        "input_sha256": fingerprint(args.panel), "delist_events_sha256": fingerprint(args.delist_events),
        "revision_daily_sha256": fingerprint(args.revision_daily),
        "test_start": str(args.test_start.date()), "prediction_weeks": scores["date"].nunique(),
        "scored_rows": len(scores), "labeled_rows": int(scores["label"].notna().sum()),
        "valuation_start": str(ledger["date"].min().date()),
        "valuation_end": str(ledger["date"].max().date()),
        "horizons": HORIZONS, "neighbors": NEIGHBORS,
        "cost_bps": BASE_COST, "sell_extra_bps": SELL_EXTRA,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"completed: {args.out}", flush=True)


if __name__ == "__main__":
    main()
