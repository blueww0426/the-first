"""Test whether persistent links and unusual source moves improve group forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import prepare_market, simulate, summarize
from .classification_research import research_views, save
from .data import load_panel
from .experiment import fingerprint, paired_intervals, period_attribution
from .group_rotation import dependency, make_group_scores, ridge_prediction

FAMILIES = ("shock_response", "mixed_centroid", "shuffled")
FILTERS = ("stable", "event", "stable_event")
STABILITY_FLOOR = 0.10
SHOCK_QUANTILE = 0.80


def edge_filters(controls, label, live_controls, peers, live_peers, baseline):
    halfway = len(label) // 2
    early = slice(0, halfway)
    late = slice(halfway, None)
    stability = []
    for peer in peers.T:
        first = dependency(peer[early], label[early], controls[early])
        second = dependency(peer[late], label[late], controls[late])
        stability.append(first * second > 0 and min(abs(first), abs(second)) >= STABILITY_FLOOR)
    stable = np.asarray(stability, dtype=bool)
    design = np.column_stack([np.ones(len(controls)), controls])
    expected_coefficients = np.linalg.lstsq(design, peers, rcond=None)[0]
    residuals = peers - design @ expected_coefficients
    expected_now = np.r_[1, live_controls] @ expected_coefficients
    event = np.abs(live_peers - expected_now) > np.quantile(np.abs(residuals), SHOCK_QUANTILE, axis=0)
    predictions, counts = {}, {}
    for rule, active in zip(FILTERS, (stable, event, stable & event)):
        counts[f"{rule}_links"] = int(active.sum())
        predictions[rule] = baseline
        if active.any():
            predictions[rule] = ridge_prediction(
                np.column_stack([controls, peers[:, active]]), label,
                np.r_[live_controls, live_peers[active]],
            )
    return predictions, counts


def forecast_accuracy(data):
    rows = []
    for family, group in data.groupby("grouping"):
        matched = group.dropna(subset=["label", "own", "network", *FILTERS])
        own_error = (matched.own - matched.label).pow(2)
        for model in ("own", "network", *FILTERS):
            error = (matched[model] - matched.label).pow(2)
            active = matched.get(f"{model}_links", pd.Series(np.nan, index=matched.index))
            triggered = active.gt(0)
            weekly_ic = [
                subset[[model, "label"]].rank().corr().iat[0, 1]
                for _, subset in matched.groupby("date") if len(subset) >= 3
            ]
            valid_ic = [value for value in weekly_ic if np.isfinite(value)]
            rows.append({
                "grouping": family, "model": model, "group_weeks": len(matched),
                "triggered_group_weeks": int(triggered.sum()) if model in FILTERS else np.nan,
                "mean_group_rank_ic": np.mean(valid_ic) if valid_ic else np.nan,
                "mse_change_vs_own": error.mean() / own_error.mean() - 1,
                "triggered_mse_change_vs_own": error[triggered].mean() / own_error[triggered].mean() - 1,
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
    market = prepare_market(panel, events)
    full_views = research_views()

    def views(*inputs):
        features = full_views(*inputs)
        return {family: features[family] for family in FAMILIES if family in features}

    scores, audit, _, _, _, _, _, predictions = make_group_scores(
        panel, market, args.test_start, views_factory=views,
        extensions=dict.fromkeys(FAMILIES, edge_filters),
    )
    print(f"{len(audit)} comparison weeks", flush=True)
    models = [f"{family}_{model}" for family in FAMILIES for model in ("own", "network", *FILTERS)]
    pairs = [
        (f"{family}_{model}", f"{family}_{reference}")
        for family in FAMILIES for model in ("network", *FILTERS)
        for reference in (("own",) if model == "network" else ("own", "network"))
    ] + [
        (f"{family}_{model}", f"shuffled_{model}")
        for family in FAMILIES if family != "shuffled" for model in ("network", *FILTERS)
    ]
    performance = []
    for scenario, (side, sell) in {"zero": (0, 0), "base": (10, 5), "double": (20, 10)}.items():
        ledger = simulate(
            panel, scores, side, sell, models=models, market=market,
            rebalance_band=0.20, sector_neutral=False,
        )
        performance.append(summarize(ledger).assign(scenario=scenario))
        if scenario == "base":
            intervals = paired_intervals(ledger, pairs=pairs)
            periods = period_attribution(ledger).query("frequency in ['Y', 'Q']")
    predictions = predictions.loc[predictions.grouping.isin(FAMILIES)]
    save(args.out, {
        "performance": pd.concat(performance, ignore_index=True),
        "paired_intervals": intervals,
        "period_attribution": periods,
        "group_accuracy": forecast_accuracy(predictions),
        "timing_audit": audit,
    }, {
        "evaluation": "historical replay",
        "input_sha256": fingerprint(args.panel), "event_sha256": fingerprint(args.delist_events),
        "weeks": len(audit), "first_signal": str(audit.date.min().date()),
        "last_signal": str(audit.date.max().date()), "last_valuation": str(audit.label_end.max().date()),
        "stability_floor": STABILITY_FLOOR, "source_shock_quantile": SHOCK_QUANTILE,
    })
    print(f"completed: {args.out}", flush=True)


if __name__ == "__main__":
    main()
