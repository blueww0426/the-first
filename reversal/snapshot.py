"""Export a research panel from the public FREE_DATA_v0 DuckDB snapshot."""

import argparse
from datetime import date
from pathlib import Path


PANEL = """
WITH bars_in_range AS (
    SELECT b.*, m.list_date, m.delist_date
    FROM bars b
    JOIN security_master m USING (security_id)
    WHERE b.trade_date BETWEEN ?::DATE AND ?::DATE
      AND m.exchange IN ('SSE', 'SZSE')
      AND b.adjustflag = '3'
), observed AS (
    SELECT b.*,
           coalesce(nullif(trim(i.industry), ''), '__unknown__') AS sector,
           coalesce(a.back_factor, 1.0) AS adjustment
    FROM bars_in_range b
    ASOF LEFT JOIN industry i
      ON b.security_id = i.security_id AND b.trade_date > i.snap_date
    ASOF LEFT JOIN adj_factors a
      ON b.security_id = a.security_id AND b.trade_date >= a.ex_date
), recent AS (
    SELECT *,
           median(CASE WHEN tradestatus = 1 AND amount > 0 THEN amount END)
             OVER history AS liquidity,
           median(CASE WHEN tradestatus = 1 AND turn > 0 AND volume > 0 AND close > 0
                       THEN close * volume / (turn / 100) END)
             OVER history AS cap_proxy,
           count(*) FILTER (WHERE tradestatus = 1 AND amount > 0)
             OVER history AS active_days
    FROM observed
    WINDOW history AS (
        PARTITION BY security_id ORDER BY trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
    )
), ranked AS (
    SELECT trade_date, security_id
    FROM recent
    WHERE tradestatus = 1 AND isST = 0 AND sector NOT IN ('__unknown__', '')
      AND trade_date - list_date >= 180
      AND (delist_date IS NULL OR delist_date > trade_date)
      AND active_days >= 16 AND cap_proxy > 0 AND open > 0 AND close > 0
    QUALIFY row_number() OVER (
        PARTITION BY trade_date ORDER BY liquidity DESC, security_id
    ) <= ?
), retained AS (
    SELECT DISTINCT security_id FROM ranked
)
SELECT b.trade_date AS date, b.security_id AS ticker, b.sector,
       b.open * b.adjustment AS open, b.close * b.adjustment AS close,
       coalesce(b.turn, 0) / 100 AS turnover, coalesce(b.cap_proxy, 1.0) AS float_cap,
       CAST(r.security_id IS NOT NULL AS INTEGER) AS eligible,
       CAST(coalesce(b.tradestatus = 1 AND b.open > 0 AND b.preclose > 0
                     AND b.open < b.preclose * 1.048, false) AS INTEGER) AS can_buy,
       CAST(coalesce(b.tradestatus = 1 AND b.open > 0 AND b.preclose > 0
                     AND b.open > b.preclose * 0.952, false) AS INTEGER) AS can_sell
FROM recent b
JOIN retained t USING (security_id)
LEFT JOIN ranked r USING (security_id, trade_date)
WHERE b.open > 0 AND b.close > 0 AND b.adjustment > 0
ORDER BY date, ticker
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--events-out", type=Path, help="Optional dated delisting events CSV")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2018, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 9, 24))
    parser.add_argument("--universe-size", type=int, default=350)
    args = parser.parse_args()
    if not args.snapshot.is_file() or args.start >= args.end or args.universe_size < 20:
        parser.error("snapshot must exist, dates must be ordered and universe size at least 20")
    if args.out.suffixes[-2:] != [".csv", ".gz"]:
        parser.error("use an output path ending in .csv.gz")
    try:
        import duckdb
    except ImportError:
        parser.error("Install the snapshot reader with: python -m pip install -r requirements-data.txt")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".partial")
    destination = temporary.resolve().as_posix().replace("'", "''")
    with duckdb.connect(str(args.snapshot), read_only=True, config={"threads": "4"}) as db:
        db.execute(
            f"COPY ({PANEL}) TO '{destination}' (FORMAT CSV, HEADER, COMPRESSION GZIP)",
            [args.start, args.end, args.universe_size],
        )
        if args.events_out:
            args.events_out.parent.mkdir(parents=True, exist_ok=True)
            db.sql(
                "SELECT security_id AS ticker, delist_date AS date "
                "FROM security_master WHERE delist_date IS NOT NULL ORDER BY date, ticker"
            ).write_csv(str(args.events_out), header=True)
    temporary.replace(args.out)
    print(f"Exported panel: {args.out}")


if __name__ == "__main__":
    main()
