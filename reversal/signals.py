"""Create weekly point-in-time signals and separately align forward labels."""

import numpy as np
import pandas as pd

FORMATION = 5
HORIZON = 5
PEER_HISTORY = 60
SIGNALS = ("raw", "industry", "peers", "conditional")


def wide(panel, name):
    return panel.pivot(index="date", columns="ticker", values=name)


def signed_rank(values):
    values = pd.Series(values)
    return 2 * (values.rank(method="average") - 0.5) / values.count() - 1


def peer_returns(history, formation, sizes, turnover, k=5):
    """Equal-weight sector return and distance-weighted nearest-peer return."""
    output = np.full((len(formation), 2), np.nan)
    complete = np.isfinite(history).all(axis=0)
    centered = history - np.nanmean(history, axis=0)
    norms = np.linalg.norm(centered, axis=0)
    valid = complete & (norms > 0) & np.isfinite(sizes) & np.isfinite(turnover)
    usable = np.flatnonzero(valid)
    if len(usable) < 4:
        return output
    normalized = centered[:, usable] / norms[usable]
    correlations = np.clip(normalized.T @ normalized, -1, 1)
    size_rank = signed_rank(sizes[usable]).to_numpy()
    turn_rank = signed_rank(turnover[usable]).to_numpy()
    distances = (
        (1 - correlations) / 2
        + 0.25 * np.abs(size_rank[:, None] - size_rank[None, :])
        + 0.25 * np.abs(turn_rank[:, None] - turn_rank[None, :])
    )
    for local, stock in enumerate(usable):
        # Freeze neighbor ordering before the five-day formation window.
        ordered = np.argsort(distances[local], kind="stable")
        ordered = ordered[ordered != local]
        # Require complete formation histories for the comparison group so that
        # suspensions or missing quotes cannot change its membership after selection.
        candidates = usable[ordered]
        picks = candidates[:k]
        if np.isfinite(formation[candidates]).all():
            output[stock, 0] = np.mean(formation[candidates])
        if np.isfinite(formation[picks]).all():
            weights = 1 / (0.10 + distances[local, ordered[:k]])
            output[stock, 1] = np.average(formation[picks], weights=weights)
    return output


def make_signals(panel):
    close = wide(panel, "close")
    opening = wide(panel, "open")
    turns = wide(panel, "turnover")
    cap = wide(panel, "float_cap")
    sector = wide(panel, "sector")
    eligible = wide(panel, "eligible").eq(1)
    revision = wide(panel, "earnings_revision") if "earnings_revision" in panel else None
    log_close = np.log(close)
    daily = log_close.diff()
    market_vol = daily.where(eligible.shift(1, fill_value=False)).mean(axis=1).rolling(20).std()
    formation_returns = log_close - log_close.shift(FORMATION)
    typical_turn = turns.rolling(20, min_periods=20).median()
    windows = pd.Series(np.arange(len(close)), index=close.index)
    last_sessions = windows.groupby(close.index.to_period("W-FRI")).last()
    rows = []
    for t in last_sessions:
        if t < PEER_HISTORY + FORMATION or t + HORIZON + 1 >= len(close):
            continue
        peer_date = t - FORMATION
        snapshot = pd.DataFrame({
            "sector": sector.iloc[t], "prior_sector": sector.iloc[peer_date],
            "raw_return": formation_returns.iloc[t],
            "turn_level": typical_turn.iloc[peer_date],
            "turn_now": turns.iloc[peer_date + 1:t + 1].mean(),
            "size": np.log(cap.iloc[peer_date]),
        })
        snapshot = snapshot.loc[eligible.iloc[peer_date]].copy()
        if snapshot.empty:
            continue
        snapshot[["sector_return", "peer_return"]] = np.nan
        history = daily.iloc[peer_date - PEER_HISTORY + 1:peer_date + 1]
        for _, group in snapshot.groupby("prior_sector", sort=False):
            names = group.index
            comparison = peer_returns(
                history[names].to_numpy(), group["raw_return"].to_numpy(),
                group["size"].to_numpy(), group["turn_level"].to_numpy(),
            )
            snapshot.loc[names, ["sector_return", "peer_return"]] = comparison
        current = eligible.iloc[t] & snapshot["sector"].eq(snapshot["prior_sector"])
        snapshot = snapshot.loc[current & snapshot["turn_level"].gt(0)].dropna()
        if len(snapshot) < 12 or not np.isfinite(market_vol.iloc[t]):
            continue
        snapshot["raw"] = signed_rank(-snapshot["raw_return"])
        snapshot["industry"] = signed_rank(snapshot["sector_return"] - snapshot["raw_return"])
        snapshot["peers"] = signed_rank(snapshot["peer_return"] - snapshot["raw_return"])
        snapshot["turn_level"] = signed_rank(snapshot["turn_level"])
        snapshot["turn_shock"] = signed_rank(snapshot["turn_now"] / typical_turn.iloc[peer_date])
        past_vol = market_vol.iloc[max(0, t - 251):t + 1].dropna()
        snapshot["stress"] = 2 * (past_vol <= market_vol.iloc[t]).mean() - 1
        if revision is not None:
            revisions = revision.iloc[peer_date + 1:t + 1][snapshot.index]
            # Zero denotes a confirmed absence of revisions. Missing is unknown.
            observed = revisions.notna().all()
            snapshot["news_known"] = observed.astype(float)
            snapshot["negative_news"] = (observed & revisions.lt(0).any()).astype(float)
        start, end = t + 1, t + HORIZON + 1
        forward = (opening.iloc[end] / opening.iloc[start] - 1).reindex(snapshot.index)
        # Label benchmark uses the full eligible signal-date cohort and excludes
        # the stock itself. The target is the same for every model variant.
        cohort = (opening.iloc[end] / opening.iloc[start] - 1).where(eligible.iloc[t])
        total = cohort.groupby(sector.iloc[t]).transform("sum")
        count = cohort.groupby(sector.iloc[t]).transform("count")
        other_return = ((total - cohort) / (count - 1).where(count > 1)).reindex(snapshot.index)
        snapshot["forward_return"] = forward
        snapshot["label"] = forward - other_return
        snapshot["date"] = close.index[t]
        snapshot["execution"] = close.index[start]
        snapshot["label_end"] = close.index[end]
        rows.append(snapshot.rename_axis("ticker").reset_index())
    if not rows:
        raise ValueError("No usable signal dates. Check history, sector breadth and coverage.")
    return pd.concat(rows, ignore_index=True)


def walk_forward(features, test_start, min_weeks=52, ridge=10.0):
    """Estimate the conditional signal using only labels known by the signal date."""
    output = features.copy()
    terms = ["peers", "turn_level", "turn_shock", "stress"]
    if "news_known" in output and output["news_known"].any():
        terms += ["news_known", "negative_news"]
    design = output[terms].copy()
    for column in terms[1:]:
        design[f"peers_x_{column}"] = design[column] * design["peers"]
    design.insert(0, "intercept", 1.0)
    matrix = design.to_numpy()
    target = output["label"].to_numpy()
    date = output["date"]
    mature = output["label_end"]
    output["conditional"] = np.nan
    coefficients = []
    penalty = np.diag([0] + [ridge] * (matrix.shape[1] - 1))
    for day, part in output.loc[date.ge(test_start)].groupby("date"):
        training = (mature.lt(day) & output["label"].notna()).to_numpy()
        if date[training].nunique() < min_weeks:
            continue
        x_train = matrix[training]
        beta = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ target[training])
        output.loc[part.index, "conditional"] = matrix[part.index] @ beta
        coefficients.append({
            "date": day, "latest_training_label_end": mature[training].max(),
            "training_weeks": date[training].nunique(), **dict(zip(design.columns, beta)),
        })
    if not coefficients:
        raise ValueError("No out-of-sample fits. Set a later test start or supply more training data.")
    return output.loc[output["conditional"].notna()].copy(), pd.DataFrame(coefficients)
