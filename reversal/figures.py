"""Render the dated excess-return path and cost grid from experiment CSVs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

STYLES = {
    "raw_state": ("Raw + state", "#aa563a"),
    "industry_state": ("Industry + state", "#63718f"),
    "peers_state": ("Peers + state", "#087f75"),
}


def save_svg(figure, path):
    figure.savefig(path, metadata={"Date": None})
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(figure)


def draw(run_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "svg.fonttype": "none", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.18,
    })
    ledger = pd.read_csv(run_dir / "daily_ledger.csv", parse_dates=["date"])
    nav = ledger.pivot(index="date", columns="model", values="nav")
    attribution = pd.read_csv(run_dir / "period_attribution.csv")
    quarters = attribution.loc[(attribution["frequency"] == "Q") & (attribution["model"] == "peers_state")]
    fig, (path, bars) = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    for key, (label, color) in STYLES.items():
        path.plot(nav.index, nav[key] / nav["benchmark"] - 1, color=color, label=label, lw=1.5)
    path.set_title("Cumulative net relative return", loc="left", fontweight="bold")
    path.legend(frameon=False, ncol=3, loc="upper left")
    bars.set_title("Quarterly relative return · peers + state", loc="left", fontweight="bold")
    bars.bar(quarters["period"], quarters["relative_return"],
             color=["#087f75" if value >= 0 else "#aa563a" for value in quarters["relative_return"]])
    bars.tick_params(axis="x", labelrotation=30)
    for axis in (path, bars):
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.axhline(0, color="#283442", lw=0.8)
    save_svg(fig, out / "relative-returns.svg")

    grid = pd.read_csv(run_dir / "cost_grid.csv")
    fig, axis = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for key, (label, color) in STYLES.items():
        points = grid.loc[(grid["model"] == key) & (grid["sell_extra_bps"] == 5)]
        axis.plot(points["side_bps"], points["annualized_relative_return"],
                  "o-", color=color, label=label, lw=1.5, ms=4)
    axis.axhline(0, color="#283442", lw=0.8)
    axis.axvline(10, color="#283442", lw=0.8, ls="--", alpha=0.55)
    axis.set_title("Net edge versus matched benchmark", loc="left", fontweight="bold")
    axis.set_xlabel("Cost per side (bps) · additional sell cost fixed at 5 bps")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(frameon=False, ncol=3, loc="upper right")
    save_svg(fig, out / "cost-grid.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.run, args.out)


if __name__ == "__main__":
    main()
