"""Compare stock classifications and weekly forecasts from market data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import prepare_market, simulate, summarize
from .data import load_panel
from .experiment import fingerprint, paired_intervals, period_attribution, rank_ic
from .group_rotation import GROUPINGS, TRAIT_DAYS, make_group_scores

VIEWS = ("liquidity", "risk", "mixed", "mixed_centroid", "shock_same", "shock_response")


def return_signatures(daily, traits, t):
    history = daily.iloc[t - TRAIT_DAYS:t][traits.index]
    index_return = history.mean(axis=1).to_numpy()
    residual = history.to_numpy() - index_return[:, None] * traits["beta"].to_numpy()
    residual -= np.nanmean(residual, axis=0)
    values = np.nan_to_num(residual)
    norm = np.linalg.norm(values, axis=0)
    normalized = np.divide(values, norm, out=np.zeros_like(values), where=norm > 1e-12)
    _, _, rotation = np.linalg.svd(normalized.T, full_matrices=False)
    signature = normalized.T @ rotation[:6].T
    return pd.DataFrame(signature, index=traits.index).add_prefix("risk_pc_")


def shock_signatures(daily, turn, traits, t):
    """Estimate each stock's same-day and following-day shock responses before t."""
    history = daily.iloc[t - TRAIT_DAYS:t][traits.index]
    market = history.mean(axis=1)
    abnormal_turn = turn.iloc[max(0, t - TRAIT_DAYS - 20):t][traits.index]
    trailing = abnormal_turn.shift().rolling(20, min_periods=10).median()
    turnover_pressure = abnormal_turn.div(trailing.where(trailing > 0)).median(axis=1)
    turnover_pressure = turnover_pressure.reindex(history.index)
    dispersion = history.std(axis=1)
    residual = history - pd.DataFrame(
        market.to_numpy()[:, None] * traits["beta"].to_numpy(),
        index=history.index, columns=history.columns,
    )
    regimes = {
        "market_up": market.ge(market.quantile(0.80)),
        "market_down": market.le(market.quantile(0.20)),
        "wide_dispersion": dispersion.ge(dispersion.quantile(0.80)),
        "turnover_surge": turnover_pressure.ge(turnover_pressure.quantile(0.80)),
    }
    responses = {}
    for horizon in (0, 1):
        outcome = residual.shift(-horizon)
        # Exclude the same terminal event day from both response horizons.
        outcome = outcome.iloc[:-1]
        centered = outcome - outcome.mean()
        for name, mask in regimes.items():
            sample = centered.loc[mask.iloc[:-1]]
            # Missing histories shrink the conditional mean toward zero.
            responses[f"{name}_{horizon}"] = sample.sum() / (sample.count() + 10)
    profiles = pd.DataFrame(responses, index=traits.index)
    return profiles.iloc[:, :len(regimes)], profiles


def research_views():
    def make(traits, daily, _cap, turn, t):
        observed = turn.iloc[t - TRAIT_DAYS:t][traits.index]
        base_turn = traits["turnover"].where(traits["turnover"] > 0)
        liquidity = pd.DataFrame({
            "log_cap": traits["log_cap"],
            "log_turn": np.log(base_turn),
            "turn_burst": observed.quantile(0.90) / base_turn,
            "zero_turn_share": observed.eq(0).sum() / TRAIT_DAYS,
        })
        liquidity = liquidity.fillna(liquidity.median()).fillna(0)
        risk = traits[["beta", "residual_vol"]].join(return_signatures(daily, traits, t))
        blend = liquidity.join(risk).join(traits["recent_return"])
        same_shock, all_shock = shock_signatures(daily, turn, traits, t)
        return {
            "liquidity": (liquidity, "principal"), "risk": (risk, "principal"),
            "mixed": (blend, "principal"), "mixed_centroid": (blend, "centroid"),
            "shock_same": (same_shock, "centroid"), "shock_response": (all_shock, "centroid"),
        }
    return make


def pairs_for(families):
    return [(f"{name}_network", f"{name}_own") for name in families] + [
        (f"{name}_network", "fine_network") for name in families if name != "fine"
    ] + [
        ("mixed_centroid_network", "mixed_network"),
        ("shock_response_network", "shock_same_network"),
        ("shock_response_network", "mixed_centroid_network"),
        ("shock_response_network", "industry_network"),
        ("shock_response_network", "shuffled_network"),
        ("shock_response_network", "benchmark"),
    ]


def group_accuracy(data):
    """Compare forecasts on matched target-group weeks within each grouping."""
    matched = data.dropna(subset=["own", "network", "label"])
    rows = []
    for name, group in matched.groupby("grouping"):
        weekly_ic = [
            sample[["own", "network", "label"]].rank().corr()["label"]
            for _, sample in group.groupby("date") if len(sample) >= 3
        ]
        mean_ic = pd.DataFrame(weekly_ic).mean()
        own_error = (group["own"] - group.label).pow(2).mean()
        for model in ("own", "network"):
            mse = (group[model] - group.label).pow(2).mean()
            rows.append({"grouping": name, "model": model, "group_weeks": len(group),
                         "mean_group_rank_ic": mean_ic.get(model, np.nan),
                         "rmse": np.sqrt(mse), "mse_improvement_vs_own": 1 - mse / own_error})
    return pd.DataFrame(rows)


def save(path, tables, metadata):
    path.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(path / f"{name}.csv", index=False)
    (path / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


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
    scores, audit, edges, _, _, _, cohesion, group_predictions = make_group_scores(
        panel, market, args.test_start, views_factory=research_views(),
    )
    print(f"{len(audit)} classification comparison weeks", flush=True)
    families = (*GROUPINGS, *VIEWS)
    models = [f"{family}_{variant}" for family in families for variant in ("own", "network")]
    ic = rank_ic(scores.dropna(subset=models), models)
    performance = []
    for scenario, (side, sell) in {"zero": (0, 0), "base": (10, 5), "double": (20, 10)}.items():
        ledger = simulate(
            panel, scores, side, sell, models=models, market=market,
            rebalance_band=0.20, sector_neutral=False,
        )
        performance.append(summarize(ledger).assign(scenario=scenario))
        if scenario == "base":
            intervals = paired_intervals(ledger, pairs=pairs_for(families))
            periods = period_attribution(ledger).query("frequency == 'Y'")
    performance = pd.concat(performance, ignore_index=True)
    meta = {
        "evaluation": "historical replay", "input_sha256": fingerprint(args.panel),
        "event_sha256": fingerprint(args.delist_events), "weeks": len(audit),
        "first_signal": str(audit.date.min().date()), "last_signal": str(audit.date.max().date()),
        "last_valuation": str(audit.label_end.max().date()),
    }
    selected = edges.loc[edges.grouping.eq("shock_response") & edges.selected]
    shock_corr = edges.loc[edges.grouping.eq("shock_response")].pivot(
        index="target", columns="source", values="partial_lead_corr",
    )
    save(args.out, {
        "performance": performance.merge(
            ic.groupby("model").rank_ic.mean().rename("mean_stock_rank_ic"), on="model", how="left",
        ),
        "paired_intervals": intervals,
        "annual_attribution": periods,
        "group_accuracy": group_accuracy(group_predictions),
        "quarterly_cohesion": cohesion,
        "latest_shock_edges": selected,
        "latest_shock_lead_matrix": shock_corr.reset_index(),
        "timing_audit": audit,
    }, meta)
    print(f"completed: {args.out}", flush=True)


if __name__ == "__main__":
    main()
