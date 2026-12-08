"""Read the daily point-in-time panel or generate an isolated synthetic fixture."""

import numpy as np
import pandas as pd

REQUIRED = (
    "date", "ticker", "sector", "open", "close", "turnover", "float_cap",
    "eligible", "can_buy", "can_sell",
)


def load_panel(path):
    panel = pd.read_csv(path, dtype={"ticker": str, "sector": str})
    missing = sorted(set(REQUIRED) - set(panel.columns))
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")
    panel["date"] = pd.to_datetime(panel["date"], format="%Y-%m-%d", errors="raise")
    if panel[["date", "ticker", "sector"]].isna().any().any():
        raise ValueError("date, ticker and sector must be populated")
    if panel.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate (date, ticker) row")
    for name in ("open", "close", "turnover", "float_cap", "eligible", "can_buy", "can_sell"):
        panel[name] = pd.to_numeric(panel[name], errors="raise")
        if not np.isfinite(panel[name]).all():
            raise ValueError(f"Non-finite value in {name}")
    if (panel[["open", "close", "float_cap"]] <= 0).any().any():
        raise ValueError("open, close and float_cap must be positive")
    if (panel["turnover"] < 0).any():
        raise ValueError("turnover cannot be negative")
    for name in ("eligible", "can_buy", "can_sell"):
        if not panel[name].isin([0, 1]).all():
            raise ValueError(f"{name} must be 0 or 1")
    if "earnings_revision" in panel:
        panel["earnings_revision"] = pd.to_numeric(panel["earnings_revision"], errors="raise")
        if np.isinf(panel["earnings_revision"]).any():
            raise ValueError("Infinite earnings revision")
    if panel.empty:
        raise ValueError("The panel is empty")
    return panel.sort_values(["date", "ticker"]).reset_index(drop=True)


def synthetic_panel(seed=72, sessions=1240, sectors=6, per_sector=12):
    """Inject partial mean reversion and permanent news to exercise the pipeline."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=sessions)
    count = sectors * per_sector
    sector_ids = np.repeat(np.arange(sectors), per_sector)
    names = [f"SIM{i:03}" for i in range(count)]
    groups = sector_ids * 2 + (np.arange(count) % 2)
    common = rng.normal(0.0002, 0.008, sessions)
    industry = rng.normal(0, 0.006, (sessions, sectors))
    peer = rng.normal(0, 0.008, (sessions, sectors * 2))
    noise = rng.normal(0, 0.006, (sessions, count))
    shock = rng.normal(0, 0.037, (sessions, count)) * (rng.random((sessions, count)) < 0.065)
    news = (rng.random((sessions, count)) < 0.20) & (shock != 0)
    shock[0] = 0
    news[0] = False
    temporary = shock * ~news
    returns = common[:, None] + industry[:, sector_ids] + peer[:, groups] + noise + shock
    returns[1:] -= 0.42 * temporary[:-1]
    returns[2:] -= 0.24 * temporary[:-2]
    returns[3:] += 0.25 * (shock * news)[:-3]
    close = 20 * np.exp(np.cumsum(returns, axis=0))
    opening = close * np.exp(-0.85 * returns + rng.normal(0, 0.001, close.shape))
    turn = rng.lognormal(-4.45, 0.23, close.shape) + 0.30 * np.abs(shock)
    capital = close * rng.lognormal(18, 0.8, count)
    blocked = rng.random(close.shape) < 0.006
    return pd.DataFrame({
        "date": np.repeat(dates.to_numpy(), count),
        "ticker": np.tile(names, sessions),
        "sector": np.tile([f"sector_{n}" for n in sector_ids], sessions),
        "open": opening.ravel(),
        "close": close.ravel(),
        "turnover": turn.ravel(),
        "float_cap": capital.ravel(),
        "eligible": 1,
        "can_buy": (~blocked).ravel().astype(int),
        "can_sell": (~blocked).ravel().astype(int),
        "earnings_revision": np.where(news, np.sign(shock), 0).ravel(),
    })
