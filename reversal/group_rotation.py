"""Walk-forward weekly group rotation and contemporaneous/directional dependence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import prepare_market, simulate, summarize, target_weights
from .data import load_panel
from .experiment import fingerprint, paired_intervals, period_attribution, rank_ic
from .signals import wide

MIN_GROUP = 8
MAX_FINE_GROUP = 28
TRAIT_DAYS = 120
TRAIN_WEEKS = 104
MIN_WEEKS = 60
TOP_EDGES = 2
RIDGE = 5.0
SEED = 309
GROUPINGS = ("industry", "fine", "shuffled")
MODELS = tuple(f"{kind}_{variant}" for kind in GROUPINGS for variant in ("own", "network"))
PAIRS = [
    ("industry_network", "industry_own"), ("fine_network", "fine_own"),
    ("shuffled_network", "shuffled_own"), ("fine_network", "industry_network"),
    ("fine_network", "shuffled_network"), ("fine_own", "industry_own"),
    ("fine_network", "benchmark"),
]


def standardized(values):
    values = np.asarray(values, dtype=float)
    center = values.mean(axis=0)
    spread = values.std(axis=0)
    return center, np.where(spread > 1e-10, spread, 1.0)


def split_by_traits(traits, method="principal"):
    """Recursively form equal-sized halves from a principal or centroid split."""
    if len(traits) <= MAX_FINE_GROUP:
        return [traits.index]
    matrix = traits.to_numpy()
    center, scale = standardized(matrix)
    unit = np.clip((matrix - center) / scale, -4, 4)
    axis = np.linalg.svd(unit, full_matrices=False)[2][0]
    axis *= np.sign(axis[np.argmax(np.abs(axis))])
    ordered = np.argsort(unit @ axis, kind="stable")
    half = len(ordered) // 2
    if method == "centroid":
        for _ in range(12):
            left = unit[ordered[:half]].mean(axis=0)
            right = unit[ordered[half:]].mean(axis=0)
            difference = ((unit - left) ** 2).sum(axis=1) - ((unit - right) ** 2).sum(axis=1)
            updated = np.argsort(difference, kind="stable")
            if set(updated[:half]) == set(ordered[:half]):
                break
            ordered = updated
    return (split_by_traits(traits.iloc[ordered[:half]], method)
            + split_by_traits(traits.iloc[ordered[half:]], method))


def groups_for_period(traits, industries, date, views=None):
    rng = np.random.default_rng(SEED + date.toordinal())
    views = {} if views is None else views
    output = {kind: {} for kind in (*GROUPINGS, *views)}
    for industry, rows in traits.groupby(industries, sort=True):
        if len(rows) < MIN_GROUP:
            continue
        output["industry"][industry] = rows.index
        splits = split_by_traits(rows)
        shuffled = rng.permutation(rows.index)
        offset = 0
        for n, members in enumerate(splits, start=1):
            label = industry if len(splits) == 1 else f"{industry} / {n}"
            output["fine"][label] = members
            output["shuffled"][label] = pd.Index(shuffled[offset:offset + len(members)])
            offset += len(members)
        for kind, (features, method) in views.items():
            for n, members in enumerate(split_by_traits(features.loc[rows.index], method), start=1):
                label = industry if len(splits) == 1 else f"{industry} / {n}"
                output[kind][label] = members
    return output


def historic_traits(daily, cap, turn, eligible, t):
    history = daily.iloc[t - TRAIT_DAYS:t]
    members = eligible.columns[eligible.iloc[t - 1]]
    history = history[members]
    market = history.mean(axis=1)
    beta = history.apply(lambda x: x.cov(market)) / market.var()
    specific = history - pd.DataFrame(market.to_numpy()[:, None] * beta.to_numpy()[None, :],
                                     index=history.index, columns=history.columns)
    traits = pd.DataFrame({
        "log_cap": np.log(cap.iloc[t - 1].reindex(members)),
        "turnover": turn.iloc[t - TRAIT_DAYS:t][members].median(),
        "beta": beta,
        "residual_vol": specific.std(),
        "recent_return": history.tail(20).sum(min_count=20),
    })
    return traits.loc[history.count().ge(100)].replace([np.inf, -np.inf], np.nan).dropna()


def baskets(values, memberships, eligible=None):
    output = {}
    for name, members in memberships.items():
        component = values[members]
        if eligible is not None:
            component = component.where(eligible[members])
        required = max(4, int(np.ceil(len(members) * 0.6)))
        output[name] = component.mean(axis=1).where(component.count(axis=1).ge(required))
    return pd.DataFrame(output, index=values.index)


def co_movement(window, grouping, quarter):
    """Measure subsequent residual correlation for the current quarter's splits."""
    residuals = {}
    for industry, members in grouping["industry"].items():
        if len(members) > MAX_FINE_GROUP:
            daily = window[members]
            residuals[industry] = daily.sub(daily.mean(axis=1), axis=0)
    rows = []
    for family, groups in grouping.items():
        if family == "industry":
            continue
        moments = []
        for label, members in groups.items():
            parent = label.rsplit(" / ", 1)[0]
            if "/" not in label or parent not in residuals:
                continue
            correlation = residuals[parent][members].corr(min_periods=25).to_numpy()
            values = correlation[np.triu_indices(len(members), k=1)]
            moments.extend(values[np.isfinite(values)])
        if moments:
            rows.append({
                "quarter": str(quarter), "grouping": family, "pairs": len(moments),
                "subsequent_mean_residual_correlation": float(np.mean(moments)),
            })
    return rows


def ridge_prediction(x, y, current):
    center, scale = standardized(x)
    design = (np.asarray(x) - center) / scale
    target = np.asarray(y) - np.mean(y)
    beta = np.linalg.solve(design.T @ design + RIDGE * np.eye(design.shape[1]), design.T @ target)
    prediction = float(np.mean(y) + (np.asarray(current) - center) / scale @ beta)
    return prediction


def dependency(x, y, controls):
    """Partial correlation after removing the target's own trend and the market."""
    design = np.column_stack([np.ones(len(controls)), controls])
    outcomes = np.column_stack([x, y])
    residuals = outcomes - design @ np.linalg.lstsq(design, outcomes, rcond=None)[0]
    norm = np.linalg.norm(residuals, axis=0)
    if (norm < 1e-10).any():
        return np.nan
    return float(residuals[:, 0] @ residuals[:, 1] / (norm[0] * norm[1]))


def fit_group(source, target, market, response, i, matured):
    own, network, edges, _, _ = fit_group_forecasts(source, target, market, response, i, matured)
    return own, network, edges


def fit_group_forecasts(source, target, market, response, i, matured, extension=None):
    own = pd.DataFrame({"own": source[target], "previous": source[target].shift(), "market": market})
    sample = own.loc[matured].assign(y=response.loc[matured, target]).dropna()
    if len(sample) < MIN_WEEKS or own.loc[i].isna().any():
        return np.nan, np.nan, [], {}, {}
    base_x = sample[own.columns].to_numpy()
    base_y = sample.y.to_numpy()
    live_base = own.loc[i].to_numpy()
    past = source.loc[sample.index].to_numpy()
    live = source.loc[i].to_numpy()
    finite = np.isfinite(past)
    edges = []
    target_pos = source.columns.get_loc(target)
    for col, candidate in enumerate(source.columns):
        matched = finite[:, col]
        if col == target_pos or matched.sum() < MIN_WEEKS or not np.isfinite(live[col]):
            continue
        peer = past[matched, col]
        lag = dependency(peer, base_y[matched], base_x[matched])
        if np.isfinite(lag):
            edges.append({
                "source": candidate, "target": target, "partial_lead_corr": lag,
                "same_week_corr": float(np.corrcoef(peer, base_x[matched, 0])[0, 1]),
                "training_weeks": int(matched.sum()), "selected": False,
            })
    ranked = sorted(edges, key=lambda edge: (-abs(edge["partial_lead_corr"]), edge["source"]))
    chosen = []
    common = np.ones(len(sample), dtype=bool)
    for edge in ranked:
        position = source.columns.get_loc(edge["source"])
        supported = common & finite[:, position]
        if supported.sum() >= MIN_WEEKS:
            chosen.append(position)
            common = supported
            edge["selected"] = True
        if len(chosen) == TOP_EDGES:
            break
    # Match the training rows for the own-only and augmented forecasts.
    baseline = ridge_prediction(base_x[common], base_y[common], live_base)
    enhanced = baseline if not chosen else ridge_prediction(
        np.column_stack([base_x[common], past[common][:, chosen]]), base_y[common],
        np.r_[live_base, live[chosen]],
    )
    forecasts, counts = {}, {}
    if extension is not None:
        forecasts, counts = extension(
            base_x[common], base_y[common], live_base, past[common][:, chosen], live[chosen], baseline,
        )
    return baseline, enhanced, edges, forecasts, counts


def make_group_scores(panel, market_data, test_start, views_factory=None, extensions=None):
    opening, _, _, eligible, sectors, _ = market_data
    close = wide(panel, "close")
    daily = np.log(close).diff()
    cap, turn = wide(panel, "float_cap"), wide(panel, "turnover")
    number = pd.Series(np.arange(len(close)), index=close.index)
    week_end = number.groupby(close.index.to_period("W-FRI")).last().to_numpy()
    week_end = week_end[week_end < len(close) - 1]
    date = close.index[week_end]
    executions = close.index[week_end + 1]
    weekly_close = close.iloc[week_end].set_axis(date)
    weekly_open = opening.iloc[week_end + 1].set_axis(date)
    roster = eligible.iloc[week_end].set_axis(date)
    weekly = weekly_close / weekly_close.shift(1) - 1
    forward = weekly_open.shift(-1) / weekly_open - 1
    market = weekly.where(roster.shift(1, fill_value=False)).mean(axis=1)
    market_next = forward.where(roster).mean(axis=1)
    label_end = pd.Series(executions, index=date).shift(-1)
    quarters = date.to_period("Q")
    output, audits, membership_audit, latest_edges, cohesion, predictions = [], [], [], [], [], []
    latest_signals = latest_groups = latest_source = None
    extensions = {} if extensions is None else extensions
    for quarter in quarters.unique():
        positions = np.flatnonzero(quarters == quarter)
        if date[positions[-1]] < test_start:
            continue
        t0 = week_end[positions[0]]
        if t0 <= TRAIT_DAYS:
            continue
        traits = historic_traits(daily, cap, turn, eligible, t0)
        views = None if views_factory is None else views_factory(traits, daily, cap, turn, t0)
        grouping = groups_for_period(traits, sectors.iloc[t0 - 1], date[positions[0]], views)
        models = [f"{kind}_{variant}" for kind in grouping for variant in ("own", "network")]
        grouped = {
            kind: (baskets(weekly, groups).sub(market, axis=0),
                   baskets(forward, groups).sub(market_next, axis=0))
            for kind, groups in grouping.items()
        }
        count_before_quarter = len(output)
        # Both source and target histories use the basket defined at this
        # quarter's start. Only outcomes already known on the scoring day fit it.
        for i in positions:
            day, end = date[i], label_end.iat[i]
            if day < test_start or pd.isna(end):
                continue
            matured = label_end.index[label_end.lt(day)][-TRAIN_WEEKS:]
            signal = pd.DataFrame(index=roster.columns[roster.loc[day]])
            edges_today, predictions_today = [], []
            for kind, groups in grouping.items():
                source, response = grouped[kind]
                signal[[f"{kind}_own", f"{kind}_network"]] = np.nan
                for target, members in groups.items():
                    # The quarter-fixed baskets are the features; trading still
                    # respects the current signal-day investment universe.
                    live = signal.index.intersection(members)
                    if len(live) < MIN_GROUP // 2:
                        continue
                    own, network, edges, forecasts, counts = fit_group_forecasts(
                        source, target, market, response, day, matured, extensions.get(kind),
                    )
                    signal.loc[live, [f"{kind}_own", f"{kind}_network"]] = [own, network]
                    for variant, forecast in forecasts.items():
                        signal.loc[live, f"{kind}_{variant}"] = forecast
                    edges_today.extend({"date": day, "grouping": kind, **edge} for edge in edges)
                    if views_factory is not None:
                        predictions_today.append({
                            "date": day, "grouping": kind, "group": target,
                            "own": own, "network": network, "label": response.at[day, target],
                            **forecasts, **counts,
                        })
            if not signal[models].notna().any().all():
                continue
            signal["label"] = forward.loc[day].reindex(signal.index) - market_next.loc[day]
            signal["date"], signal["execution"], signal["label_end"] = day, executions[i], end
            output.append(signal.rename_axis("ticker").reset_index())
            predictions.extend(predictions_today)
            audits.append({
                "date": day, "label_end": end, "last_training_label_end": label_end.loc[matured].max(),
                "training_weeks": len(matured), "coarse_groups": len(grouping["industry"]),
                "fine_groups": len(grouping["fine"]),
            })
            latest_edges = edges_today
            latest_signals = signal
            latest_groups = grouping["fine"]
            latest_source = grouped["fine"][0].loc[:day].tail(TRAIN_WEEKS)
        if len(output) > count_before_quarter:
            if views_factory is not None:
                observed = daily.loc[output[count_before_quarter]["date"].iat[0]:output[-1]["date"].iat[0]]
                cohesion.extend(co_movement(observed, grouping, quarter))
            membership_audit = [
                {"quarter": str(quarter), "grouping": kind, "group": name, "members": len(members),
                 **traits.loc[members].median().to_dict()}
                for kind, groups in grouping.items() for name, members in groups.items()
            ]
    if not output:
        raise ValueError("No walk-forward group portfolios")
    weights = target_weights(latest_signals.index, None, latest_signals["fine_network"])
    plan = []
    for name, members in latest_groups.items():
        live = latest_signals.index.intersection(members)
        if live.empty:
            continue
        day = latest_signals["date"].iat[0]
        neutral = len(live) / len(weights)
        plan.append({
            "signal_date": day, "execution": latest_signals["execution"].iat[0],
            "group": name, "eligible_members": len(live), "week_excess": latest_source.at[day, name],
            "predicted_excess": latest_signals.at[live[0], "fine_network"],
            "benchmark_weight": neutral, "target_weight": weights.loc[live].sum(),
            "active_weight": weights.loc[live].sum() - neutral,
        })
    return (
        pd.concat(output, ignore_index=True), pd.DataFrame(audits), pd.DataFrame(latest_edges),
        pd.DataFrame(membership_audit), latest_source.corr(min_periods=MIN_WEEKS), pd.DataFrame(plan),
        pd.DataFrame(cohesion), pd.DataFrame(predictions),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--delist-events", type=Path)
    parser.add_argument("--test-start", type=pd.Timestamp, default=pd.Timestamp("2024-01-01"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    events = pd.read_csv(args.delist_events, parse_dates=["date"]) if args.delist_events else None
    market = prepare_market(panel, events)
    scores, audit, edges, membership, same_week, plan, _, _ = make_group_scores(panel, market, args.test_start)
    print(f"{audit.date.nunique()} evaluated group rotation weeks", flush=True)
    ic = rank_ic(scores.dropna(subset=list(MODELS)), MODELS)
    performance, intervals, periods = [], [], []
    for scenario, (side, sell) in {"zero": (0, 0), "base": (10, 5), "double": (20, 10)}.items():
        ledger = simulate(
            panel, scores, side, sell, models=MODELS, market=market,
            rebalance_band=0.20, sector_neutral=False,
        )
        performance.append(summarize(ledger).assign(scenario=scenario))
        if scenario == "base":
            intervals.append(paired_intervals(ledger, pairs=PAIRS))
            periods.append(period_attribution(ledger).query("frequency == 'Y'"))
    data = {
        "performance": pd.concat(performance, ignore_index=True).merge(
            ic.groupby("model").rank_ic.mean().rename("mean_stock_rank_ic"), on="model", how="left",
        ),
        "paired_intervals": pd.concat(intervals, ignore_index=True),
        "annual_attribution": pd.concat(periods, ignore_index=True),
        "latest_dependencies": edges, "latest_groups": membership, "latest_targets": plan,
        "latest_same_week_matrix": same_week.rename_axis("group").reset_index(),
        "latest_lead_matrix": edges.loc[edges.grouping.eq("fine")].pivot(
            index="target", columns="source", values="partial_lead_corr",
        ).reset_index(),
        "timing_audit": audit, "weekly_rank_ic": ic,
    }
    manifest = {
        "evaluation": "historical replay", "panel_sha256": fingerprint(args.panel),
        "delist_events_sha256": fingerprint(args.delist_events),
        "weeks": audit.date.nunique(), "first_signal": str(audit.date.min().date()),
        "last_signal": str(audit.date.max().date()), "last_valuation": str(audit.label_end.max().date()),
        "max_fine_group": MAX_FINE_GROUP, "min_class_size": MIN_GROUP, "trait_days": TRAIT_DAYS,
        "training_weeks": TRAIN_WEEKS, "min_training_weeks": MIN_WEEKS, "max_link_sources": TOP_EDGES,
        "ridge": RIDGE, "placebo_seed": SEED, "rebalance_band": 0.20,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in data.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"completed: {args.out}", flush=True)


if __name__ == "__main__":
    main()
