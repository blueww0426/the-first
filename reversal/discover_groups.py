"""Discover directed stock groups and confirm candidate links in chronological splits."""

import argparse
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .classification_research import save
from .data import load_panel
from .experiment import fingerprint
from .group_rotation import baskets, split_by_traits
from .signals import wide

DISCOVERY = 104
CONFIRMATION = 52
RANDOM_REPEATS = 20
HAC_LAGS = 3


def normalized_residuals(values, controls):
    residuals = np.zeros_like(values)
    for col, series in enumerate(values.T):
        good = np.isfinite(series) & np.isfinite(controls[:, col]).all(axis=1)
        x = controls[good, col]
        y = series[good]
        residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        norm = np.linalg.norm(residual)
        if norm > 1e-12:
            residuals[good, col] = residual / norm
    return residuals


def network_groups(source, prior, outcome, market):
    """Cluster source and receiver signatures from the asymmetric lead matrix."""
    n, stocks = source.shape
    common = np.broadcast_to(np.column_stack([np.ones(n), market])[:, None, :], (n, stocks, 2))
    x = normalized_residuals(source.to_numpy(), common)
    controls = np.concatenate([common, source.to_numpy()[..., None], prior.to_numpy()[..., None]], axis=2)
    y = normalized_residuals(outcome.to_numpy(), controls)
    cross = x.T @ y
    direction = cross - cross.T
    vectors, magnitudes, _ = np.linalg.svd(direction, full_matrices=False)
    # An even number of singular vectors retains whole planes of the skew matrix.
    k = min(6, len(magnitudes))
    embedded = vectors[:, :k] * np.sqrt(magnitudes[:k])
    parts = split_by_traits(pd.DataFrame(embedded, index=source.columns), "centroid")
    return {f"G{i:02}": group for i, group in enumerate(parts, 1)}


def measures(source, own, prior, outcome, market, expected_sign=None):
    sample = np.column_stack([source, own, prior, outcome, market])
    sample = sample[np.isfinite(sample).all(axis=1)]
    n = len(sample)
    if n < 25:
        return np.nan, np.nan, np.nan, n
    x = np.column_stack([np.ones(n), sample[:, [1, 2, 4]]])
    pair = sample[:, [0, 3]]
    residual = pair - x @ np.linalg.lstsq(x, pair, rcond=None)[0]
    source_error, target_error = residual.T
    denom = source_error @ source_error
    norm = np.linalg.norm(source_error) * np.linalg.norm(target_error)
    if norm < 1e-12 or denom < 1e-12:
        return np.nan, np.nan, np.nan, n
    beta = (source_error @ target_error) / denom
    score = source_error * (target_error - beta * source_error)
    variance = score @ score
    for lag in range(1, HAC_LAGS + 1):
        variance += 2 * (1 - lag / (HAC_LAGS + 1)) * (score[lag:] @ score[:-lag])
    se = sqrt(max(0, variance) * n / (n - 5)) / denom
    p = 0.5 * erfc(expected_sign * beta / (sqrt(2) * se)) if expected_sign and se > 0 else np.nan
    return float(source_error @ target_error / norm), beta, p, n


def edge_table(grouping, weekly, prior_weekly, forward, market, splits):
    source = baskets(weekly, grouping)
    prior = baskets(prior_weekly, grouping)
    outcome = baskets(forward, grouping)
    first, confirmation, final = splits

    def evaluate(leader, target, rows, sign=None):
        return measures(
            source.loc[rows, leader], source.loc[rows, target], prior.loc[rows, target],
            outcome.loc[rows, target], market.loc[rows], sign,
        )

    discovery = {
        (a, b): evaluate(a, b, first)[0] for a in grouping for b in grouping if a != b
    }
    rows = []
    for target in grouping:
        viable = [
            (abs(r), a, r, discovery[b, a])
            for (a, b), r in discovery.items()
            if b == target and np.isfinite(r) and abs(r) > abs(discovery[b, a])
        ]
        if not viable:
            continue
        _, leader, lead, reverse = max(viable)
        sign = np.sign(lead)
        confirm, _, p, n = evaluate(leader, target, confirmation, sign)
        future, beta, check, test_n = evaluate(leader, target, final, sign)
        reverse_confirm = evaluate(target, leader, confirmation)[0]
        reverse_test = evaluate(target, leader, final)[0]
        rows.append({
            "source": leader, "target": target, "discovery_corr": lead, "discovery_reverse": reverse,
            "confirmation_corr": confirm, "confirmation_reverse": reverse_confirm,
            "confirmation_p": p, "confirmation_weeks": n,
            "test_corr": future, "test_reverse": reverse_test, "test_beta": beta,
            "test_p": check, "test_weeks": test_n,
        })
    return pd.DataFrame(rows)


def holm(pvalues):
    ordered = pvalues.dropna().sort_values()
    adjusted = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    return adjusted.reindex(pvalues.index)


def summarize_members(members):
    return pd.DataFrame([
        {"year": year, "method": method, "group": group, "size": len(rows),
         "tickers": " ".join(sorted(rows.ticker)),
         "top_industries": " / ".join(
             f"{name} ({count})" for name, count in rows.industry.value_counts().head(3).items()),
         }
        for (year, method, group), rows in members.groupby(["year", "method", "group"])
    ])


def track_replicated(edges, members, audit, weekly, prior, forward, market, ends):
    rows = []
    for edge in edges.loc[edges.replicated & edges.method.eq("network")].itertuples():
        after = audit.loc[edge.year, "test_last_label"]
        dates = ends.index[(ends.index > after) & ends.notna()]
        if len(dates) < 25:
            continue
        groups = {
            name: part.ticker.to_list()
            for name, part in members.loc[members.year.eq(edge.year) & members.method.eq("network")
                                          & members.group.isin([edge.source, edge.target])].groupby("group")
        }
        current = baskets(weekly.loc[dates], groups)
        previous = baskets(prior.loc[dates], groups)
        next_week = baskets(forward.loc[dates], groups)
        corr, beta, p, n = measures(current[edge.source], current[edge.target], previous[edge.target],
                                    next_week[edge.target], market.loc[dates], np.sign(edge.discovery_corr))
        reverse = measures(current[edge.target], current[edge.source], previous[edge.source],
                           next_week[edge.source], market.loc[dates])[0]
        rows.append({
            "formation_year": edge.year, "source": edge.source, "target": edge.target,
            "first_signal": dates[0], "last_signal": dates[-1], "last_label": ends[dates[-1]],
            "weeks": n, "lead_corr": corr, "reverse_corr": reverse, "beta": beta, "one_sided_p": p,
        })
    return pd.DataFrame(rows, columns=[
        "formation_year", "source", "target", "first_signal", "last_signal", "last_label",
        "weeks", "lead_corr", "reverse_corr", "beta", "one_sided_p",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-year", type=int, default=2024)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    close, opening = wide(panel, "close"), wide(panel, "open")
    eligible, sector = wide(panel, "eligible").eq(1), wide(panel, "sector")
    last = pd.Series(np.arange(len(close)), index=close.index).groupby(close.index.to_period("W-FRI"))
    positions = last.last().to_numpy()
    positions = positions[positions < len(close) - 1]
    dates = close.index[positions]
    executions = close.index[positions + 1]
    weekly = close.iloc[positions].pct_change(fill_method=None)
    roster = eligible.reindex(dates)
    market = weekly.where(roster.shift(1, fill_value=False)).mean(axis=1)
    next_open = opening.iloc[positions + 1].set_axis(dates)
    raw_forward = next_open.shift(-1) / next_open - 1
    market_forward = raw_forward.where(roster).mean(axis=1)
    weekly = weekly.sub(market, axis=0)
    forward = raw_forward.sub(market_forward, axis=0)
    prior = weekly.shift()
    ends = pd.Series(executions, index=dates).shift(-1)
    findings, members, audit = [], [], []
    for year in range(args.first_year, dates[-1].year + 1):
        boundary, next_year = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        matured = dates[(dates < boundary) & ends.lt(boundary)]
        final = dates[(dates >= boundary) & (dates < next_year) & ends.notna()]
        if len(matured) < DISCOVERY + CONFIRMATION or len(final) < 25:
            continue
        confirm = matured[-CONFIRMATION:]
        # Purge discovery observations whose holding interval reaches confirmation.
        first = matured[ends.loc[matured].lt(confirm[0])][-DISCOVERY:]
        if len(first) < DISCOVERY:
            continue
        freeze = first[-1]
        list_at_freeze = roster.columns[roster.loc[freeze]]
        good = weekly.loc[first, list_at_freeze].notna().mean().ge(0.90)
        pool = good.index[good & forward.loc[first, list_at_freeze].notna().mean().ge(0.90)]
        splits = (first, confirm, final)
        network = network_groups(weekly.loc[first, pool], prior.loc[first, pool],
                                 forward.loc[first, pool], market.loc[first])
        industry = {label: part.index for label, part in sector.loc[freeze, pool].dropna().groupby(
            sector.loc[freeze, pool]) if len(part) >= 8}
        groupings = {"network": network, "industry": industry}
        rng = np.random.default_rng(year)
        for repeat in range(RANDOM_REPEATS):
            shuffled = rng.permutation(pool)
            sizes = np.cumsum([len(group) for group in network.values()])[:-1]
            groupings[f"random_{repeat:02}"] = dict(zip(network, map(pd.Index, np.split(shuffled, sizes))))
        for method, grouping in groupings.items():
            results = edge_table(grouping, weekly[pool], prior[pool], forward[pool], market, splits)
            if not results.empty:
                findings.append(results.assign(year=year, method=method))
            if method in ("network", "industry"):
                for group, names in grouping.items():
                    members.extend({"year": year, "method": method, "group": group, "ticker": ticker,
                                    "industry": sector.at[freeze, ticker]} for ticker in names)
        audit.append({
            "year": year, "stocks": len(pool), "network_groups": len(network), "industry_groups": len(industry),
            "discovery_start": first[0], "discovery_end": first[-1], "discovery_last_label": ends[first[-1]],
            "confirmation_start": confirm[0], "confirmation_end": confirm[-1],
            "confirmation_last_label": ends[confirm[-1]], "test_start": final[0], "test_end": final[-1],
            "test_last_label": ends[final[-1]],
        })
        print(f"{year}: {len(pool)} stocks, {len(network)} network groups", flush=True)

    edges = pd.concat(findings, ignore_index=True)
    edges["confirmation_holm"] = edges.groupby(["year", "method"]).confirmation_p.transform(holm)
    edges["confirmation_direction"] = edges.confirmation_corr.abs() > edges.confirmation_reverse.abs()
    edges["confirmed"] = edges.confirmation_holm.le(0.10) & edges.confirmation_direction
    edges["test_sign_matches"] = edges.test_corr * edges.discovery_corr > 0
    edges["test_direction"] = edges.test_corr.abs() > edges.test_reverse.abs()
    edges["test_holm"] = np.nan
    confirmed = edges.loc[edges.confirmed]
    edges.loc[confirmed.index, "test_holm"] = confirmed.groupby(["year", "method"]).test_p.transform(holm)
    edges["replicated"] = edges.test_holm.le(0.10) & edges.test_direction
    summary = edges.groupby(["year", "method"]).agg(
        candidates=("source", "size"), confirmation_raw_p10=("confirmation_p", lambda p: p.le(.10).sum()),
        confirmed=("confirmed", "sum"), same_sign_test=("test_sign_matches", "sum"),
        replicated=("replicated", "sum"), test_abs_corr=("test_corr", lambda x: x.abs().median()),
    ).reset_index()
    membership = pd.DataFrame(members)
    timing = pd.DataFrame(audit).set_index("year")
    tracking = track_replicated(edges, membership, timing, weekly, prior, forward, market, ends)
    save(args.out, {"candidates": edges.loc[edges.method.isin(("network", "industry"))],
                    "summary": summary, "members": summarize_members(membership),
                    "timing_audit": timing.reset_index(), "fixed_group_tracking": tracking}, {
        "input_sha256": fingerprint(args.panel), "evaluation": "chronological historical replay",
        "discovery_weeks": DISCOVERY, "confirmation_weeks": CONFIRMATION, "random_repeats": RANDOM_REPEATS,
        "hac_lags": HAC_LAGS, "holm_threshold": 0.10,
    })


if __name__ == "__main__":
    main()
