"""Reconstruct point-in-time analyst EPS revisions from report-level exports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPORT_FIELDS = {"ticker", "report_date", "institution", "fiscal_period", "eps"}
FIELD_ALIASES = {
    "ticker": ("ts_code", "Stkcd", "证券代码"),
    "report_date": ("Rptdt", "报告公布日", "报告日期"),
    "institution": ("研究机构代码", "Brokern", "org_name", "研究机构名称", "证券公司名称"),
    "fiscal_period": ("quarter", "Fenddt", "预测终止日"),
    "eps": ("Feps", "每股收益"),
}


def dates(values, errors="raise"):
    text = values.astype("string").str.strip()
    return pd.to_datetime(text.str.replace("-", "", regex=False), format="%Y%m%d", errors=errors)


def normalized_reports(report_file, security_map=None):
    table = pd.read_csv(report_file, dtype="string")
    for name, aliases in FIELD_ALIASES.items():
        if name not in table:
            source = next((column for column in aliases if column in table), None)
            if source:
                table = table.rename(columns={source: name})
    if not REPORT_FIELDS.issubset(table):
        raise ValueError(f"Missing analyst report columns: {sorted(REPORT_FIELDS - set(table))}")
    platform_date = table.get("DeclareDate")
    availability = table.get("available_date", platform_date)
    table = table[list(sorted(REPORT_FIELDS))].copy()
    table["ticker"] = table["ticker"].str.strip().str.upper()
    table["institution"] = table["institution"].str.strip()
    ticker = table["ticker"].str.extract(r"^(\d{6})\.(SH|SZ)$")
    exchange = ticker[1].map({"SH": "SSE", "SZ": "SZSE"})
    table["ticker"] = table["ticker"].where(
        ticker[0].isna(), "CN:" + exchange + ":" + ticker[0],
    )
    plain = table["ticker"].str.fullmatch(r"\d{1,6}").fillna(False)
    if plain.any() and security_map is not None:
        # CSMAR can export bare codes. Join them against verified exchange codes
        # from the actual market panel. Reports outside the panel are irrelevant.
        table.loc[plain, "ticker"] = table.loc[plain, "ticker"].str.zfill(6).map(security_map)
        table = table.loc[table["ticker"].notna()].copy()
    if not table["ticker"].str.fullmatch(r"CN:(SSE|SZSE):\d{6}").fillna(False).all():
        raise ValueError("Use Tushare 600000.SH or canonical CN:SSE:600000 ticker format")
    table["report_date"] = dates(table["report_date"], errors="coerce")
    fiscal = table["fiscal_period"].str.strip().str.upper().str.extract(
        r"^(\d{4})(?:Q4|-12-31|1231)$", expand=False,
    )
    table["fiscal_year"] = pd.to_numeric(fiscal, errors="coerce")
    table["eps"] = pd.to_numeric(table["eps"], errors="coerce")
    if availability is not None:
        known_dates = [table["report_date"], dates(availability, errors="coerce")]
        if platform_date is not None:
            public = dates(platform_date, errors="coerce")
            known_dates.append(public)
        table["report_date"] = pd.concat(known_dates, axis=1).max(axis=1)
        if platform_date is not None:
            table.loc[public.isna(), "report_date"] = pd.NaT
    table = table.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["report_date", "institution", "eps", "fiscal_year"],
    )
    table = table.loc[table["institution"].ne("") & table["fiscal_year"].ge(table.report_date.dt.year)]
    return table


def daily_revisions(table, trading_days, start=None, end=None, max_age_days=180):
    """Only compare the same institution, security and forecast fiscal year."""
    calendar = pd.DatetimeIndex(trading_days).drop_duplicates().sort_values().as_unit("ns")
    if len(calendar) < 2:
        raise ValueError("At least two exchange sessions are required")
    keys = ["ticker", "institution", "fiscal_year"]
    # Day-only exports cannot establish within-day order. Use the institution's
    # median published estimate that day and release it the next exchange session.
    daily = (table.groupby([*keys, "report_date"], as_index=False)["eps"].median()
             .sort_values([*keys, "report_date"]))
    histories = daily.groupby(keys)
    previous = histories["eps"].shift()
    gap = (daily["report_date"] - histories["report_date"].shift()).dt.days
    paired = daily.loc[previous.notna() & gap.le(max_age_days)].copy()
    paired["change"] = np.sign(paired["eps"] - previous.loc[paired.index])
    index = calendar.searchsorted(paired["report_date"].to_numpy(dtype="datetime64[ns]"), side="right")
    paired["effective"] = pd.Series(calendar.take(index.clip(max=len(calendar) - 1)), index=paired.index)
    paired = paired.loc[
        (index < len(calendar)) & paired["report_date"].ge(calendar[0])
        & paired["effective"].dt.year.eq(paired["fiscal_year"])
    ]
    if paired.empty:
        raise ValueError("No comparable same-institution, same-year forecast pairs")
    coverage = calendar[(calendar >= (start or calendar[0])) & (calendar <= (end or calendar[-1]))]
    rows = []
    for (ticker, year), group in paired.groupby(["ticker", "fiscal_year"]):
        observed = group.groupby("effective")["change"].mean().sort_index()
        session = coverage[coverage.year == year]
        position = observed.index.searchsorted(session, side="right") - 1
        valid = position >= 0
        latest = observed.index.take(position.clip(min=0))
        covered = valid & ((session - latest).days <= max_age_days)
        effective_dates = session[covered]
        if len(effective_dates):
            rows.append(pd.DataFrame({
                "ticker": ticker, "date": effective_dates,
                # A covered session with no update has a measured zero.
                "earnings_revision": observed.reindex(effective_dates, fill_value=0).to_numpy(),
            }))
    if not rows:
        raise ValueError("Comparable forecast pairs do not cover the requested dates")
    return pd.concat(rows, ignore_index=True).sort_values(["date", "ticker"])


def attach_revisions(panel, path):
    daily = pd.read_csv(path, dtype={"ticker": str}, parse_dates=["date"])
    required = {"date", "ticker", "earnings_revision"}
    if set(daily) != required or daily[list(required)].isna().any().any():
        raise ValueError("Revision CSV requires complete date, ticker, earnings_revision columns")
    if not np.isfinite(daily["earnings_revision"]).all():
        raise ValueError("Revisions must be finite")
    return panel.drop(columns="earnings_revision", errors="ignore").merge(
        daily, on=["date", "ticker"], how="left", validate="one_to_one",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", required=True, type=Path, nargs="+")
    parser.add_argument("--calendar", required=True, type=Path, help="CSV or compressed panel with date")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    calendar_data = pd.read_csv(
        args.calendar, usecols=lambda name: name in {"date", "ticker"}, dtype="string",
    )
    calendar = dates(pd.Series(calendar_data["date"].unique()))
    security_map = None
    if "ticker" in calendar_data:
        tickers = pd.Index(calendar_data["ticker"].dropna().unique())
        codes = tickers.str.rsplit(":", n=1).str[-1]
        unique = ~codes.duplicated(keep=False)
        security_map = dict(zip(codes[unique], tickers[unique]))
    reports = pd.concat(
        [normalized_reports(path, security_map) for path in args.reports], ignore_index=True,
    ).drop_duplicates()
    result = daily_revisions(reports, calendar)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"{len(result):,} stock-session rows with observed EPS revision coverage")


if __name__ == "__main__":
    main()
