"""Run the same research protocol on synthetic or externally supplied data."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .backtest import simulate, summarize
from .data import load_panel, synthetic_panel
from .signals import SIGNALS, make_signals, walk_forward


def signal_diagnostics(scores):
    rows = []
    for day, group in scores.groupby("date"):
        for model in SIGNALS:
            sample = group.loc[group["label"].notna()].sort_values([model, "ticker"])
            if len(sample) < 10:
                continue
            low, high = sample.head(len(sample) // 5), sample.tail(len(sample) // 5)
            rows.append({
                "date": day, "model": model, "scored": len(group), "labeled": len(sample),
                "rank_ic": sample[model].rank().corr(sample["label"].rank()),
                "top20_industry_excess": high["label"].mean(),
                "bottom20_industry_excess": low["label"].mean(),
                "top_minus_bottom": high["label"].mean() - low["label"].mean(),
            })
    return pd.DataFrame(rows, columns=[
        "date", "model", "scored", "labeled", "rank_ic", "top20_industry_excess",
        "bottom20_industry_excess", "top_minus_bottom",
    ])


def condition_diagnostics(scores):
    rows = []
    severe = scores.loc[scores["peers"].ge(0.60)]
    groups = {
        "turnover_elevated": severe["turn_shock"].ge(0.60),
        "turnover_typical": severe["turn_shock"].abs().le(0.20),
        "market_high_stress": severe["stress"].ge(0.60),
        "market_other": severe["stress"].lt(0.60),
    }
    if "news_known" in severe:
        known = severe["news_known"].eq(1)
        groups["negative_revision"] = known & severe["negative_news"].eq(1)
        groups["no_negative_revision"] = known & severe["negative_news"].eq(0)
    for label, condition in groups.items():
        sample = severe.loc[condition, ["date", "label"]].dropna()
        by_date = sample.groupby("date")["label"].mean()
        rows.append({
            "condition": label, "observations": len(sample), "weeks": len(by_date),
            "mean_forward_industry_excess": by_date.mean(),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--panel", type=Path)
    parser.add_argument("--source-note", help="Provider, extraction date and availability caveats")
    parser.add_argument("--delist-events", type=Path, help="CSV of verified delist ticker and date")
    parser.add_argument("--test-start", type=pd.Timestamp)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cost-bps", type=float, default=10)
    parser.add_argument("--sell-extra-bps", type=float, default=5)
    parser.add_argument("--turnover-limit", type=float, default=0.30)
    args = parser.parse_args()
    if args.panel and (args.test_start is None or not args.source_note):
        parser.error("--panel requires --test-start and --source-note")
    if not all(
        np.isfinite(cost) and 0 <= cost < 500
        for cost in (args.cost_bps, args.sell_extra_bps)
    ) or not 0 < args.turnover_limit <= 1:
        parser.error("invalid cost or turnover settings")
    panel = synthetic_panel() if args.demo else load_panel(args.panel)
    events = None
    if args.delist_events:
        events = pd.read_csv(args.delist_events, dtype={"ticker": str})
        if set(events) != {"ticker", "date"} or events.isna().any().any():
            parser.error("--delist-events must contain complete ticker and date columns")
        events["date"] = pd.to_datetime(events["date"], format="%Y-%m-%d", errors="raise")
        if events["ticker"].duplicated().any():
            parser.error("--delist-events has duplicate tickers")
    if args.test_start is None:
        dates = sorted(panel["date"].unique())
        args.test_start = pd.Timestamp(dates[int(len(dates) * 0.65)])
    features = make_signals(panel)
    scores, coefficients = walk_forward(features, args.test_start)
    diagnostics = signal_diagnostics(scores)
    ledger = simulate(
        panel, scores, args.cost_bps, args.sell_extra_bps, args.turnover_limit, events,
    )
    performance = summarize(ledger)
    sensitivity = []
    for multiplier in (0, 1, 2):
        if multiplier == 1:
            summary = performance
        else:
            summary = summarize(simulate(
                panel, scores, args.cost_bps * multiplier, args.sell_extra_bps * multiplier,
                args.turnover_limit, events,
            ))
        sensitivity.append(summary.assign(cost_multiplier=multiplier))

    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "performance": performance, "portfolio_daily": ledger, "weekly_signals": scores,
        "signal_diagnostics": diagnostics, "condition_diagnostics": condition_diagnostics(scores),
        "model_coefficients": coefficients, "cost_sensitivity": pd.concat(sensitivity),
    }.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    input_hashes = {}
    for label, path in (("input", args.panel), ("delist_events", args.delist_events)):
        if path:
            with path.open("rb") as source:
                input_hashes[f"{label}_sha256"] = file_digest(source, "sha256").hexdigest()
    manifest = {
        "data_kind": "synthetic_fixture" if args.demo else "externally_supplied",
        "source_note": "Generated to exercise the code. No market evidence." if args.demo else args.source_note,
        **input_hashes,
        "test_start": str(args.test_start.date()),
        "first_prediction": str(scores["date"].min().date()),
        "last_prediction": str(scores["date"].max().date()),
        "panel_rows": len(panel), "prediction_weeks": scores["date"].nunique(),
        "unlabeled_predictions": int(scores["label"].isna().sum()),
        "cost_bps": args.cost_bps, "sell_extra_bps": args.sell_extra_bps,
        "turnover_limit": args.turnover_limit, "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    heading = (
        "合成数据运行记录 · 仅用于校验程序" if args.demo else "外部数据回测 · 请核对数据来源和口径"
    )
    columns = [
        "model", "annualized_return", "annualized_relative_return",
        "max_drawdown", "avg_rebalance_turnover",
    ]
    lines = [
        f"# {heading}", "", f"样本外信号周数：{manifest['prediction_weeks']}", "",
        "| 策略 | 年化收益 | 年化相对收益 | 最大回撤 | 平均调仓单边换手 |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, *values in performance[columns].itertuples(index=False, name=None):
        lines.append("| " + " | ".join([model, *(f"{value:.2%}" for value in values)]) + " |")
    lines += [
        "", "完整信息见 manifest.json。多空分组差仅用于诊断，组合回测全部为多头。",
        "基准是同一时点股票池的模拟等权组合，按与各策略相同的成交规则记账。",
    ]
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{manifest['data_kind']}: {manifest['prediction_weeks']} prediction weeks. {args.out}")


if __name__ == "__main__":
    main()
