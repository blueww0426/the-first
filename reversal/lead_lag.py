"""Walk-forward equity lead–lag research with symmetric and placebo neighbors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import prepare_market, simulate, summarize
from .data import load_panel
from .experiment import fingerprint, paired_intervals, period_attribution, rank_ic
from .signals import fit_variants, signed_rank, wide

HISTORY = 120
NEIGHBORS = 5
SEED = 601
HORIZONS = (1, 3, 5)
EXTRA_TERMS = {
    "own": ("own_day",),
    "industry_lag": ("own_day", "industry_shock"),
    "symmetric_lag": ("own_day", "industry_shock", "symmetric_shock"),
    "directed_lag": ("own_day", "industry_shock", "directed_shock"),
    "placebo_lag": ("own_day", "industry_shock", "placebo_shock"),
}
MODELS = {name: ("own_week", True, False) for name in EXTRA_TERMS}
PAIRS = [
    ("industry_lag", "own"), ("symmetric_lag", "industry_lag"),
    ("placebo_lag", "industry_lag"), ("directed_lag", "industry_lag"),
    ("directed_lag", "symmetric_lag"), ("directed_lag", "placebo_lag"),
    ("directed_lag", "own"), ("directed_lag", "benchmark"),
]
COSTS = {"zero": (0, 0), "base": (10, 5), "double": (20, 10)}


def standardized_history(values):
    centered = values - values.mean(axis=0)
    scale = np.linalg.norm(centered, axis=0)
    return np.divide(centered, scale, out=np.zeros_like(values), where=scale > 1e-12)


def neighbor_sets(history, sizes, rng, k=NEIGHBORS):
    """Rows are targets. Directed scores link yesterday's source to today's target."""
    standardized = standardized_history(history)
    symmetric = standardized.T @ standardized
    lagged = standardized_history(history[:-1]).T @ standardized_history(history[1:])
    directed = lagged.T.copy()
    np.fill_diagonal(symmetric, -np.inf)
    np.fill_diagonal(directed, -np.inf)
    sizes = np.asarray(sizes, dtype=float)
    distance = np.abs(sizes[:, None] - sizes[None, :])
    np.fill_diagonal(distance, np.inf)
    size_matched = np.argsort(distance, axis=1, kind="stable")[:, :min(2 * k, len(sizes) - 1)]
    return (
        np.argsort(-symmetric, axis=1, kind="stable")[:, :k],
        np.argsort(-directed, axis=1, kind="stable")[:, :k],
        np.stack([rng.choice(row, size=k, replace=False) for row in size_matched]),
    )


def excess_return(values, cohort, sectors, selected):
    eligible = values.where(cohort)
    group = eligible.groupby(sectors)
    total, count = group.transform("sum"), group.transform("count")
    other = (total - eligible) / (count - 1).where(count > 1)
    return (values - other).reindex(selected)


def make_lead_lag_features(panel):
    close, opening = wide(panel, "close"), wide(panel, "open")
    sector = wide(panel, "sector")
    eligible = wide(panel, "eligible").eq(1)
    cap = wide(panel, "float_cap")
    turns = wide(panel, "turnover")
    log_close = np.log(close)
    daily = log_close.diff()
    market = daily.where(eligible.shift(1, fill_value=False)).mean(axis=1)
    volatility = market.rolling(20).std()
    weekly_position = pd.Series(np.arange(len(close)), index=close.index)
    weekly_position = weekly_position.groupby(close.index.to_period("W-FRI")).last()
    typical_turn = turns.rolling(20, min_periods=20).median().shift(1)
    rows = []
    for t in weekly_position:
        if t <= HISTORY or t + max(HORIZONS) + 1 >= len(close):
            continue
        date = close.index[t]
        previous = eligible.iloc[t - 1]
        sector_then = sector.iloc[t - 1]
        cohort = sector_then.loc[previous]
        historical = daily.iloc[t - HISTORY:t]
        day_return = daily.iloc[t]
        rng = np.random.default_rng(SEED + date.toordinal())
        stocks = []
        for _, groups in cohort.groupby(cohort, sort=True):
            names = groups.index
            past = historical[names].to_numpy()
            now = day_return[names].to_numpy()
            sizes = np.log(cap.iloc[t - 1][names].to_numpy())
            valid = np.isfinite(past).all(axis=0) & np.isfinite(sizes)
            if valid.sum() <= NEIGHBORS:
                continue
            candidates = names[valid]
            past, now, sizes = past[:, valid], now[valid], sizes[valid]
            other_past = (past.sum(axis=1, keepdims=True) - past) / (len(now) - 1)
            symmetric, directed, placebo = neighbor_sets(past - other_past, sizes, rng)
            # Avoid changing the historical graph using information from t.
            if not np.isfinite(now).all():
                continue
            other_today = (now.sum() - now) / (len(now) - 1)
            shocks = now - other_today
            stocks.append(pd.DataFrame({
                "own_day": shocks, "industry_shock": other_today - market.iat[t],
                "symmetric_shock": shocks[symmetric].mean(axis=1),
                "directed_shock": shocks[directed].mean(axis=1),
                "placebo_shock": shocks[placebo].mean(axis=1),
            }, index=candidates))
        if not stocks or not np.isfinite(volatility.iat[t]):
            continue
        frame = pd.concat(stocks)
        membership = eligible.iloc[t] & sector.iloc[t].eq(sector_then)
        frame = frame.loc[membership].copy()
        frame["own_week"] = -(log_close.iloc[t] - log_close.iloc[t - 5]).reindex(frame.index)
        frame["turn_level"] = typical_turn.iloc[t].reindex(frame.index).where(lambda v: v > 0)
        frame["turn_shock"] = turns.iloc[t].reindex(frame.index) / frame["turn_level"]
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        if len(frame) < 12:
            continue
        recent_vol = volatility.iloc[max(0, t - 251):t + 1].dropna()
        frame["own_abs_rank"] = frame["own_day"].abs().rank(pct=True)
        frame[frame.columns.drop("own_abs_rank")] = frame.drop(columns="own_abs_rank").apply(signed_rank)
        frame["stress"] = 2 * (recent_vol <= volatility.iat[t]).mean() - 1
        execution = t + 1
        for horizon in HORIZONS:
            mark = execution + horizon
            future = opening.iloc[mark] / opening.iloc[execution] - 1
            frame[f"label_{horizon}"] = excess_return(
                future, eligible.iloc[t], sector.iloc[t], frame.index,
            )
        interval = opening.iloc[execution] / close.iloc[t] - 1
        frame["overnight_excess"] = excess_return(
            interval, eligible.iloc[t], sector.iloc[t], frame.index,
        )
        frame["label"] = frame["label_5"]
        frame["date"], frame["execution"] = date, close.index[execution]
        frame["label_end"] = close.index[execution + max(HORIZONS)]
        rows.append(frame.rename_axis("ticker").reset_index())
    if not rows:
        raise ValueError("No shared lead–lag sample")
    return pd.concat(rows, ignore_index=True)


def response_paths(scores):
    """Descriptive spreads, with overnight movement separate from executable returns."""
    paths = []
    for day, all_stocks in scores.groupby("date"):
        for sample, frame in [
            ("all", all_stocks),
            ("quiet_target", all_stocks.loc[all_stocks["own_abs_rank"].le(0.50)]),
        ]:
            for signal in ("industry_shock", "symmetric_shock", "directed_shock", "placebo_shock"):
                for label in ("overnight_excess", "label_1", "label_3", "label_5"):
                    valid = frame.dropna(subset=[label]).sort_values([signal, "ticker"])
                    count = len(valid) // 5
                    if count < 2:
                        continue
                    high, low = valid.tail(count)[label].mean(), valid.head(count)[label].mean()
                    paths.append({
                        "date": day, "sample": sample, "signal": signal, "label": label,
                        "top_mean": high, "bottom_mean": low, "spread": high - low, "per_tail": count,
                    })
    return pd.DataFrame(paths)


def response_intervals(paths, block=4, draws=2000):
    """Pair event-spread comparisons by signal week."""
    rows = []
    for (sample, label), subset in paths.groupby(["sample", "label"]):
        values = subset.pivot(index="date", columns="signal", values="spread").dropna()
        count = len(values)
        if count < block:
            continue
        rng = np.random.default_rng(SEED)
        starts = rng.integers(0, count - block + 1, size=(draws, (count + block - 1) // block))
        indices = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, :count]
        reference = values["directed_shock"].to_numpy()
        for comparator in ("zero", "symmetric_shock", "placebo_shock"):
            spread = reference if comparator == "zero" else reference - values[comparator].to_numpy()
            low, high = np.percentile(spread[indices].mean(axis=1), [2.5, 97.5])
            rows.append({
                "sample": sample, "label": label, "comparator": comparator, "weeks": count,
                "mean_spread_increment": spread.mean(), "ci_2_5": low, "ci_97_5": high,
                "block_weeks": block, "draws": draws,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--delist-events", type=Path)
    parser.add_argument("--test-start", type=pd.Timestamp, default=pd.Timestamp("2024-01-01"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    events = pd.read_csv(args.delist_events, parse_dates=["date"]) if args.delist_events else None
    features = make_lead_lag_features(panel)
    print(f"shared features: {len(features):,} stock-weeks", flush=True)
    scores, audit = fit_variants(features, args.test_start, MODELS, additional_terms=EXTRA_TERMS)
    market = prepare_market(panel, events)
    cost_rows, comparisons, periods = [], [], []
    ic = rank_ic(scores, MODELS)
    for scenario, (side, sell) in COSTS.items():
        ledger = simulate(panel, scores, side, sell, models=MODELS, market=market, rebalance_band=0.20)
        cost_rows.append(summarize(ledger).assign(scenario=scenario, side_bps=side, sell_extra_bps=sell))
        if scenario != "base":
            continue
        for period, subset in [
            ("full_replay", ledger),
            ("2024_2025", ledger.loc[ledger["date"].dt.year.isin([2024, 2025])]),
            ("2026_to_cutoff", ledger.loc[ledger["date"].dt.year.eq(2026)]),
        ]:
            if subset["date"].nunique() >= 20:
                comparisons.append(paired_intervals(subset, pairs=PAIRS).assign(period=period))
        periods.append(period_attribution(ledger).query("frequency in ['Y', 'Q']"))
        first, last = ledger["date"].min(), ledger["date"].max()
    paths = response_paths(scores)
    mean_path = paths.groupby(["sample", "signal", "label"], as_index=False).agg(
        weeks=("date", "size"), high=("top_mean", "mean"), low=("bottom_mean", "mean"),
        spread=("spread", "mean"), mean_per_tail=("per_tail", "mean"),
    )
    outputs = {
        "portfolios": pd.concat(cost_rows, ignore_index=True).merge(
            ic.groupby("model")["rank_ic"].mean().rename("mean_rank_ic"), on="model", how="left",
        ),
        "paired_intervals": pd.concat(comparisons, ignore_index=True),
        "period_attribution": pd.concat(periods, ignore_index=True),
        "response_path": mean_path, "response_intervals": response_intervals(paths),
        "weekly_response": paths, "weekly_ic": ic, "timing_audit": audit,
    }
    manifest = {
        "evaluation": "historical replay with sequential estimation",
        "input_sha256": fingerprint(args.panel), "delist_events_sha256": fingerprint(args.delist_events),
        "start": str(first.date()), "end": str(last.date()), "weeks": scores["date"].nunique(),
        "predictions": len(scores), "labeled": int(scores["label"].notna().sum()),
        "history_sessions": HISTORY, "max_peers": NEIGHBORS,
        "placebo_seed": SEED, "rebalance_band": 0.20,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"completed: {args.out}")


if __name__ == "__main__":
    main()
