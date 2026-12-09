"""Create weekly point-in-time signals and separately align forward labels."""

import numpy as np
import pandas as pd

FORMATION = 5
HORIZON = 5
PEER_HISTORY = 60
SIGNALS = ("raw", "industry", "peers", "conditional")
RESIDUAL_COLUMNS = ("market_industry_return", "market_industry_peer_return", "residual_peer_return")


def wide(panel, name):
    return panel.pivot(index="date", columns="ticker", values=name)


def signed_rank(values):
    values = pd.Series(values)
    return 2 * (values.rank(method="average") - 0.5) / values.count() - 1


def regularized_fitted_return(history, formation, stock_returns, ridge=10.0):
    """Predict formation log return using a fit on the preceding window only."""
    mean = history.mean(axis=0)
    scale = history.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized = (history - mean) / scale
    penalty = np.eye(history.shape[1]) * ridge
    beta = np.linalg.solve(standardized.T @ standardized + penalty,
                           standardized.T @ (stock_returns - stock_returns.mean()))
    return float(len(formation) * stock_returns.mean() + ((formation - mean) / scale).sum(axis=0) @ beta)


def residual_correlation(history, broad, ridge=10.0):
    """Correlation of trailing residuals after market and sector subtraction."""
    count = history.shape[1]
    sector = (history.sum(axis=1, keepdims=True) - history) / (count - 1)
    factors = np.stack([broad, sector - broad], axis=-1).transpose(1, 0, 2)
    factors -= factors.mean(axis=1, keepdims=True)
    scale = factors.std(axis=1, keepdims=True)
    factors /= np.where(scale > 1e-12, scale, 1)
    targets = (history - history.mean(axis=0)).T[..., None]
    transposed = factors.transpose(0, 2, 1)
    coefficients = np.linalg.solve(transposed @ factors + ridge * np.eye(2), transposed @ targets)
    residuals = (targets - factors @ coefficients)[..., 0]
    norms = np.linalg.norm(residuals, axis=1, keepdims=True)
    normalized = np.divide(residuals, norms, out=np.zeros_like(residuals), where=norms > 1e-12)
    return np.clip(normalized @ normalized.T, -1, 1)


def peer_returns(history, formation, sizes, turnover, neighbors=(5,), observed=None, market=None):
    """Equal-weight sector return and distance-weighted nearest-peer return."""
    count = 1 + len(neighbors) + (len(RESIDUAL_COLUMNS) if market is not None else 0)
    output = np.full((len(formation), count), np.nan)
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
    traits = (
        0.25 * np.abs(size_rank[:, None] - size_rank[None, :])
        + 0.25 * np.abs(turn_rank[:, None] - turn_rank[None, :])
    )
    distances = (1 - correlations) / 2 + traits
    residual_distances = None
    if market is not None and np.isfinite(market[:, usable]).all():
        clean_corr = residual_correlation(history[:, usable], market[:len(history), usable])
        residual_distances = (1 - clean_corr) / 2 + traits
    for local, stock in enumerate(usable):
        # Freeze neighbor ordering before the five-day formation window.
        ordered = np.argsort(distances[local], kind="stable")
        ordered = ordered[ordered != local]
        # Require complete formation histories for the comparison group so that
        # suspensions or missing quotes cannot change its membership after selection.
        candidates = usable[ordered]
        if np.isfinite(formation[candidates]).all():
            output[stock, 0] = np.mean(formation[candidates])
        for column, k in enumerate(neighbors, start=1):
            picks = candidates[:k]
            if np.isfinite(formation[picks]).all():
                weights = 1 / (0.10 + distances[local, ordered[:k]])
                output[stock, column] = np.average(formation[picks], weights=weights)
        if residual_distances is not None and np.isfinite(output[stock, :1 + len(neighbors)]).all():
            other = observed[:, candidates]
            broad = market[:, stock]
            if not np.isfinite(other).all():
                continue
            industry = other.mean(axis=1)
            factors = np.column_stack([broad, industry - broad])
            cut = len(history)
            target = history[:, stock]
            col = 1 + len(neighbors)
            output[stock, col] = regularized_fitted_return(factors[:cut], factors[cut:], target)
            for col, distance in enumerate((distances, residual_distances), start=col + 1):
                picks = np.argsort(distance[local], kind="stable")
                picks = picks[picks != local][:5]
                weights = 1 / (0.10 + distance[local, picks])
                peer = np.average(observed[:, usable[picks]], axis=1, weights=weights)
                augmented = np.column_stack([factors, peer - industry])
                output[stock, col] = regularized_fitted_return(augmented[:cut], augmented[cut:], target)
    return output


def make_signals(panel, horizons=(HORIZON,), neighbors=(5,), *, residual_models=False):
    close = wide(panel, "close")
    opening = wide(panel, "open")
    turns = wide(panel, "turnover")
    cap = wide(panel, "float_cap")
    sector = wide(panel, "sector")
    eligible = wide(panel, "eligible").eq(1)
    revision = wide(panel, "earnings_revision") if "earnings_revision" in panel else None
    log_close = np.log(close)
    daily = log_close.diff()
    market_members = daily.where(eligible.shift(1, fill_value=False))
    market_vol = market_members.mean(axis=1).rolling(20).std()
    if residual_models:
        market_count = market_members.notna().sum(axis=1)
        market_total = market_members.sum(axis=1)
    formation_returns = log_close - log_close.shift(FORMATION)
    typical_turn = turns.rolling(20, min_periods=20).median()
    windows = pd.Series(np.arange(len(close)), index=close.index)
    last_sessions = windows.groupby(close.index.to_period("W-FRI")).last()
    peer_columns = [f"peer_return_{k}" for k in neighbors]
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
        comparison_columns = ["sector_return", *peer_columns]
        if residual_models:
            comparison_columns.extend(RESIDUAL_COLUMNS)
        snapshot[comparison_columns] = np.nan
        historical_start = peer_date - PEER_HISTORY + 1
        history = daily.iloc[historical_start:peer_date + 1]
        if residual_models:
            observed = daily.iloc[historical_start:t + 1]
            market_window = market_members.loc[observed.index]
            total = market_total.loc[observed.index].to_numpy()[:, None]
            count = market_count.loc[observed.index].to_numpy()[:, None]
        for _, group in snapshot.groupby("prior_sector", sort=False):
            names = group.index
            local_observed = local_market = None
            if residual_models:
                own = market_window[names].to_numpy()
                included = np.isfinite(own)
                denominator = count - included
                local_market = np.divide(
                    total - np.where(included, own, 0), denominator,
                    out=np.full(own.shape, np.nan), where=denominator > 0,
                )
                local_observed = observed[names].to_numpy()
            comparison = peer_returns(
                history[names].to_numpy(), group["raw_return"].to_numpy(),
                group["size"].to_numpy(), group["turn_level"].to_numpy(), neighbors,
                local_observed, local_market,
            )
            snapshot.loc[names, comparison_columns] = comparison
        current = eligible.iloc[t] & snapshot["sector"].eq(snapshot["prior_sector"])
        snapshot = snapshot.loc[current & snapshot["turn_level"].gt(0)].dropna()
        if len(snapshot) < 12 or not np.isfinite(market_vol.iloc[t]):
            continue
        snapshot["raw"] = signed_rank(-snapshot["raw_return"])
        snapshot["industry"] = signed_rank(snapshot["sector_return"] - snapshot["raw_return"])
        for k in neighbors:
            name = "peers" if k == 5 else f"peers_{k}"
            snapshot[name] = signed_rank(snapshot[f"peer_return_{k}"] - snapshot["raw_return"])
        snapshot["peer_return"] = snapshot["peer_return_5"]
        if residual_models:
            snapshot["market_industry"] = signed_rank(snapshot[RESIDUAL_COLUMNS[0]] - snapshot["raw_return"])
            snapshot["market_industry_peer"] = signed_rank(snapshot[RESIDUAL_COLUMNS[1]] - snapshot["raw_return"])
            snapshot["residual_peer"] = signed_rank(snapshot[RESIDUAL_COLUMNS[2]] - snapshot["raw_return"])
        snapshot["turn_level"] = signed_rank(snapshot["turn_level"])
        snapshot["turn_shock"] = signed_rank(snapshot["turn_now"] / typical_turn.iloc[peer_date])
        past_vol = market_vol.iloc[max(0, t - 251):t + 1].dropna()
        snapshot["stress"] = 2 * (past_vol <= market_vol.iloc[t]).mean() - 1
        if revision is not None:
            revisions = revision.iloc[peer_date + 1:t + 1][snapshot.index]
            # Zero denotes a confirmed absence of revisions. Missing is unknown.
            observed = revisions.notna().all() | revisions.fillna(0).ne(0).any()
            snapshot["news_known"] = observed.astype(float)
            snapshot["negative_news"] = (observed & revisions.lt(0).any()).astype(float)
        start = t + 1
        for horizon in horizons:
            suffix = "" if horizon == HORIZON else f"_{horizon}"
            end = start + horizon
            if end >= len(close):
                snapshot[f"label{suffix}"] = np.nan
                snapshot[f"label_end{suffix}"] = pd.NaT
                continue
            forward = opening.iloc[end] / opening.iloc[start] - 1
            # The benchmark uses the eligible signal-date cohort, excluding self.
            cohort = forward.where(eligible.iloc[t])
            grouped = cohort.groupby(sector.iloc[t])
            count = grouped.transform("count")
            other = (grouped.transform("sum") - cohort) / (count - 1).where(count > 1)
            if horizon == HORIZON:
                snapshot["forward_return"] = forward.reindex(snapshot.index)
            snapshot[f"label{suffix}"] = (forward - other).reindex(snapshot.index)
            snapshot[f"label_end{suffix}"] = close.index[end]
        snapshot["date"] = close.index[t]
        snapshot["execution"] = close.index[start]
        rows.append(snapshot.rename_axis("ticker").reset_index())
    if not rows:
        raise ValueError("No usable signal dates. Check history, sector breadth and coverage.")
    return pd.concat(rows, ignore_index=True)


def walk_forward(features, test_start, min_weeks=52, ridge=10.0):
    """Estimate the conditional signal using only labels known by the signal date."""
    news = "news_known" in features and features["news_known"].any()
    return fit_variants(
        features, test_start, {"conditional": ("peers", True, news)}, min_weeks, ridge,
    )


def fit_variants(features, test_start, variants, min_weeks=52, ridge=10.0, *,
                 nonlinear_models=(), additional_terms=None):
    """Reuse one rolling return target, training set and Ridge penalty for all arms."""
    output = features.copy()
    designs = {}
    for name, (deviation, conditioned, news) in variants.items():
        terms = ["turn_level", "turn_shock", "stress"] if conditioned else []
        if news:
            terms += ["news_known", "negative_news"]
        design = output[[deviation, *terms]].copy()
        for column in terms:
            design[f"{deviation}_x_{column}"] = design[column] * design[deviation]
        if name in nonlinear_models:
            score = design[deviation]
            design["weak_tail"] = (score - 0.60).clip(lower=0)
            design["strong_tail"] = (-score - 0.60).clip(lower=0)
            design["shock_tail_x_deviation"] = score * (output["turn_shock"] - 0.60).clip(lower=0)
            design["stress_tail_x_deviation"] = score * (output["stress"] - 0.60).clip(lower=0)
        if additional_terms and name in additional_terms:
            design = pd.concat([design, output[list(additional_terms[name])]], axis=1)
        design.insert(0, "intercept", 1.0)
        penalty = np.diag([0] + [ridge] * (design.shape[1] - 1))
        designs[name] = (design.to_numpy(), design.columns, penalty)
        output[name] = np.nan
    target = output["label"].to_numpy()
    date = output["date"]
    mature = output["label_end"]
    coefficients = []
    for day, part in output.loc[date.ge(test_start)].groupby("date"):
        training = (mature.lt(day) & output["label"].notna()).to_numpy()
        if date[training].nunique() < min_weeks:
            continue
        audit = {
            "date": day, "latest_training_label_end": mature[training].max(),
            "training_weeks": date[training].nunique(),
        }
        for name, (matrix, columns, penalty) in designs.items():
            x_train = matrix[training]
            beta = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ target[training])
            output.loc[part.index, name] = matrix[part.index] @ beta
            coefficients.append(audit | {"model": name, **dict(zip(columns, beta))})
    if not coefficients:
        raise ValueError("No out-of-sample fits. Set a later test start or supply more training data.")
    return output.dropna(subset=list(variants)).copy(), pd.DataFrame(coefficients)
