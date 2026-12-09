"""Long-only sector-matched allocation and next-open cash/units ledger."""

import numpy as np
import pandas as pd

from .signals import SIGNALS, signed_rank, wide


def target_weights(cohort, sectors, scores=None, tilt=0.50):
    """Tilt equal weights with optional target sector neutrality."""
    benchmark = pd.Series(1 / len(cohort), index=cohort)
    if scores is None:
        return benchmark
    scores = scores.reindex(cohort)
    rank = signed_rank(scores).fillna(0)
    sector_average = rank.mean() if sectors is None else rank.groupby(sectors).transform("mean")
    return benchmark * (1 + tilt * (rank - sector_average))


def prepare_market(panel, delist_events=None):
    opening = wide(panel, "open")
    can_buy = wide(panel, "can_buy").eq(1)
    can_sell = wide(panel, "can_sell").eq(1)
    eligible = wide(panel, "eligible").eq(1)
    sectors = wide(panel, "sector")
    terminal_dates = pd.Series(pd.NaT, index=opening.columns, dtype="datetime64[ns]")
    if delist_events is not None:
        terminal_dates = delist_events.set_index("ticker")["date"].reindex(opening.columns)
    return opening, can_buy, can_sell, eligible, sectors, terminal_dates.to_numpy(dtype="datetime64[ns]")


def simulate(panel, signals, cost_bps=10, sell_extra_bps=5, max_turnover=0.30,
             delist_events=None, *, models=SIGNALS, market=None, valuation_end=None,
             rebalance_band=0.0, sector_neutral=True):
    if market is None:
        market = prepare_market(panel, delist_events)
    opening, can_buy, can_sell, eligible, sectors, mark_expiry = market
    rate = cost_bps / 10_000
    sale_rate = (cost_bps + sell_extra_bps) / 10_000
    cohorts = {}
    for signal_date, group in signals.groupby("date"):
        universe = eligible.columns[eligible.loc[signal_date]]
        overview = group.set_index("ticker")
        exec_date = group["execution"].iat[0]
        cohorts[exec_date] = {
            key: target_weights(
                universe, sectors.loc[signal_date] if sector_neutral else None,
                overview[key] if key != "benchmark" else None,
            ).reindex(opening.columns, fill_value=0).to_numpy()
            for key in ("benchmark", *models)
        }
    ledger = []
    end = signals["label_end"].max() if valuation_end is None else valuation_end
    period = opening.loc[min(cohorts):end]
    for model in ("benchmark", *models):
        units = np.zeros(opening.shape[1])
        last_marks = np.zeros_like(units)
        cash = previous_nav = 1.0
        for day, row in period.iterrows():
            price = row.to_numpy(dtype=float)
            missing_price = ~np.isfinite(price)
            expired = missing_price & (mark_expiry <= day.to_datetime64())
            writeoff = (units[expired] * last_marks[expired]).sum()
            written_off = ",".join(opening.columns[expired & (units > 1e-12)])
            units[expired] = 0
            if np.any((units > 1e-12) & missing_price):
                missing = opening.columns[(units > 1e-12) & missing_price].tolist()
                raise ValueError(f"No open valuation for held stocks on {day.date()}: {missing}")
            marks = np.where(missing_price, 0, price)
            last_marks = np.where(missing_price, last_marks, price)
            marked = units * marks
            nav_before = cash + marked.sum()
            bought = sold = cost = blocked = drift = 0.0
            if day in cohorts:
                target = cohorts[day][model]
                desired = target * nav_before - marked
                if rebalance_band and day != period.index[0]:
                    average_weight = 1 / (target > 0).sum()
                    deferred = (target > 0) & (np.abs(desired) < rebalance_band * average_weight * nav_before)
                    desired[deferred] = 0.0
                planned = max(np.maximum(desired, 0).sum(), np.maximum(-desired, 0).sum())
                limit = nav_before if day == period.index[0] else max_turnover * nav_before
                if planned > limit:
                    desired *= limit / planned
                permitted = np.where(desired >= 0, can_buy.loc[day], can_sell.loc[day])
                permitted &= marks > 0
                blocked = np.abs(desired[~permitted]).sum()
                desired = np.where(permitted, desired, 0)
                sell = np.maximum(-desired, 0)
                sold = sell.sum()
                cash += sold * (1 - sale_rate)
                buy = np.maximum(desired, 0)
                if buy.sum() * (1 + rate) > cash:
                    buy *= cash / (buy.sum() * (1 + rate))
                bought = buy.sum()
                cash -= bought * (1 + rate)
                cost = bought * rate + sold * sale_rate
                units += np.divide(buy - sell, marks, out=np.zeros_like(marks), where=marks > 0)
                drift = np.abs(units * marks / (nav_before - cost) - target).sum() / 2
            nav = cash + (units * marks).sum()
            if not np.isclose(nav, nav_before - cost, atol=1e-10):
                raise AssertionError("Cash/positions do not reconcile after trading")
            if cash < -1e-10 or units.min() < -1e-10:
                raise AssertionError("Long-only cash or holdings invariant failed")
            ledger.append({
                "date": day, "model": model, "nav": nav, "daily_return": nav / previous_nav - 1,
                "cash": cash, "one_way_turnover": max(bought, sold) / nav_before,
                "cost": cost, "blocked_notional": blocked, "target_drift": drift,
                "rebalance": day in cohorts, "delist_writeoff": writeoff, "delist_tickers": written_off,
            })
            previous_nav = nav
    return pd.DataFrame(ledger)


def summarize(ledger):
    nav = ledger.pivot(index="date", columns="model", values="nav")
    rows = []
    for name, history in ledger.groupby("model", sort=False):
        returns = history["daily_return"]
        wealth = np.r_[1.0, history["nav"].to_numpy()]
        vol = returns.std(ddof=1) * np.sqrt(252)
        relative = nav[name].iat[-1] / nav["benchmark"].iat[-1]
        rows.append({
            "model": name, "sessions": len(history), "net_return": wealth[-1] - 1,
            "annualized_return": wealth[-1] ** (252 / len(history)) - 1,
            "annualized_relative_return": relative ** (252 / len(history)) - 1,
            "annualized_vol": vol, "sharpe_rf_zero": returns.mean() * 252 / vol if vol else np.nan,
            "max_drawdown": (wealth / np.maximum.accumulate(wealth) - 1).min(),
            "avg_rebalance_turnover": history.loc[history["rebalance"], "one_way_turnover"].mean(),
            "trading_cost": history["cost"].sum(),
            "delist_writeoff": history["delist_writeoff"].sum(),
        })
    return pd.DataFrame(rows)
