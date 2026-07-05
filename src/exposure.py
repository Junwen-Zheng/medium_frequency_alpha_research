from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import (
    _forward_1d_returns,
    _period_end_rebalance_dates,
    backtest_cost_sensitivity,
    make_market_neutral_weights,
    performance_metrics,
)


DEFAULT_TICKER_GROUPS = {
    "mega_cap_tech": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO"],
    "financials": ["JPM", "MA", "V"],
    "energy": ["XOM"],
    "healthcare": ["UNH"],
    "consumer": ["COST", "HD"],
}

STAGE8_TICKER_GROUPS = {
    "mega_cap_tech": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO"],
    "broader_technology": ["AMD", "ORCL", "CRM", "ADBE", "CSCO", "IBM", "INTC", "QCOM"],
    "financials": ["JPM", "BAC", "GS", "MS", "V", "MA", "AXP", "BLK"],
    "healthcare": ["UNH", "JNJ", "LLY", "MRK", "PFE", "ABBV", "TMO", "ABT"],
    "energy": ["XOM", "CVX", "COP", "SLB"],
    "consumer": ["COST", "HD", "WMT", "MCD", "NKE", "SBUX", "TGT"],
    "industrials": ["CAT", "GE", "BA", "HON", "UPS", "RTX"],
    "communications": ["NFLX", "DIS", "CMCSA", "TMUS"],
    "utilities": ["NEE", "SO", "DUK"],
    "materials": ["LIN", "APD", "FCX"],
    "real_estate": ["PLD", "AMT"],
}


STAGE8_UNIVERSE_NAME = "broader_sector_balanced_public_ohlcv"


def flatten_ticker_groups(ticker_groups: dict[str, list[str]]) -> list[str]:
    tickers: list[str] = []
    for group_tickers in ticker_groups.values():
        for ticker in group_tickers:
            if ticker not in tickers:
                tickers.append(ticker)
    return tickers


def ticker_to_group_map(ticker_groups: dict[str, list[str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group, tickers in ticker_groups.items():
        for ticker in tickers:
            mapping[ticker] = group
    return mapping


def _monthly_weight_matrix(
    scores: pd.Series,
    long_q: float,
    short_q: float,
) -> pd.DataFrame:
    weights = make_market_neutral_weights(
        scores,
        long_q=long_q,
        short_q=short_q,
        rebalance_frequency="ME",
    )

    if weights.empty:
        return pd.DataFrame()

    return weights.unstack("ticker").fillna(0.0).sort_index()


def _forward_return_matrix(
    ohlcv: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
) -> pd.DataFrame:
    fwd = _forward_1d_returns(ohlcv)
    return (
        fwd.unstack("ticker")
        .reindex(index=index, columns=columns)
        .fillna(0.0)
    )


def _safe_beta(y: pd.Series, x: pd.Series) -> float:
    aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()

    if len(aligned) < 2:
        return float("nan")

    x_var = aligned["x"].var(ddof=1)

    if abs(float(x_var)) < 1e-12:
        return float("nan")

    return float(aligned["y"].cov(aligned["x"]) / x_var)


def _safe_corr(y: pd.Series, x: pd.Series) -> float:
    aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()

    if len(aligned) < 2:
        return float("nan")

    return float(aligned["y"].corr(aligned["x"]))


def _universe_equal_weight_returns(
    ohlcv: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
) -> pd.Series:
    fwd = _forward_return_matrix(ohlcv, index=index, columns=columns)
    return fwd.mean(axis=1).rename("universe_equal_weight_return")


def _portfolio_daily_from_weights(
    weights: pd.DataFrame,
    ohlcv: pd.DataFrame,
    cost_bps_grid: list[float] | tuple[float, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if weights.empty:
        return pd.DataFrame(), pd.DataFrame()

    weights = weights.fillna(0.0).sort_index()
    fwd = _forward_return_matrix(ohlcv, weights.index, weights.columns)
    gross = weights.mul(fwd).sum(axis=1, min_count=1).fillna(0.0).rename("gross_return")
    turnover = weights.diff().abs().sum(axis=1).rename("turnover")

    if not turnover.empty:
        turnover.iloc[0] = weights.iloc[0].abs().sum()

    daily_frames = []
    summary_rows = []
    for cost_bps in cost_bps_grid:
        cost_bps = float(cost_bps)
        costs = turnover * (cost_bps / 10000.0)
        net = (gross - costs).rename("net_return")
        daily = pd.DataFrame(
            {
                "gross_return": gross,
                "turnover": turnover,
                "trading_cost": costs,
                "net_return": net,
            }
        )
        daily.index.name = "date"
        daily_frames.append(daily)

        metrics = performance_metrics(
            net,
            turnover,
            gross_returns=gross,
            costs=costs,
        )
        metrics["cost_bps"] = cost_bps
        summary_rows.append(metrics)

    daily_by_cost = pd.concat(
        daily_frames,
        keys=[float(x) for x in cost_bps_grid],
        names=["cost_bps", "date"],
    )
    summary = pd.DataFrame(summary_rows).sort_values("cost_bps").reset_index(drop=True)

    return daily_by_cost, summary


def _equal_weight_summary(
    ohlcv: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
    cost_bps_grid: list[float] | tuple[float, ...],
    strategy_name: str,
    universe_name: str | None = None,
    include_exposure_cols: bool = False,
) -> pd.DataFrame:
    gross = _universe_equal_weight_returns(ohlcv, index=index, columns=columns)
    turnover = pd.Series(0.0, index=gross.index, name="turnover")

    if not turnover.empty:
        turnover.iloc[0] = 1.0

    rows = []
    for cost_bps in cost_bps_grid:
        cost_bps = float(cost_bps)
        costs = turnover * (cost_bps / 10000.0)
        net = gross - costs

        metrics = performance_metrics(
            net,
            turnover,
            gross_returns=gross,
            costs=costs,
        )

        row = {"strategy": strategy_name, "cost_bps": cost_bps, "num_days": int(len(net))}
        if universe_name is not None:
            row["universe_name"] = universe_name
        row.update(metrics)
        if include_exposure_cols:
            row["beta_to_universe_equal_weight"] = _safe_beta(net, gross)
            row["correlation_to_universe_equal_weight"] = _safe_corr(net, gross)
        rows.append(row)

    return pd.DataFrame(rows)


def monthly_ticker_exposure(
    scores: pd.Series,
    ohlcv: pd.DataFrame,
    long_q: float,
    short_q: float,
) -> pd.DataFrame:
    weights = _monthly_weight_matrix(scores, long_q, short_q)

    if weights.empty:
        return pd.DataFrame()

    fwd = _forward_return_matrix(ohlcv, weights.index, weights.columns)
    contribution = weights.mul(fwd).sum(axis=0)

    rows = []
    for ticker in weights.columns:
        w = weights[ticker]
        rows.append(
            {
                "ticker": ticker,
                "average_weight": float(w.mean()),
                "average_abs_weight": float(w.abs().mean()),
                "average_long_weight": float(w.where(w > 0.0, 0.0).mean()),
                "average_short_weight": float(w.where(w < 0.0, 0.0).mean()),
                "pct_days_long": float((w > 1e-12).mean()),
                "pct_days_short": float((w < -1e-12).mean()),
                "pct_days_nonzero": float((w.abs() > 1e-12).mean()),
                "contribution_to_gross_return": float(contribution.get(ticker, 0.0)),
            }
        )

    return pd.DataFrame(rows).sort_values(
        "average_abs_weight",
        ascending=False,
    ).reset_index(drop=True)


def monthly_group_exposure(
    scores: pd.Series,
    long_q: float,
    short_q: float,
    ticker_groups: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    weights = _monthly_weight_matrix(scores, long_q, short_q)

    if weights.empty:
        return pd.DataFrame()

    if ticker_groups is None:
        ticker_groups = DEFAULT_TICKER_GROUPS

    rows = []
    for group, tickers in ticker_groups.items():
        members = [ticker for ticker in tickers if ticker in weights.columns]

        if not members:
            continue

        group_weights = weights[members]
        net_weight = group_weights.sum(axis=1)
        abs_weight = group_weights.abs().sum(axis=1)
        long_weight = group_weights.where(group_weights > 0.0, 0.0).sum(axis=1)
        short_weight = group_weights.where(group_weights < 0.0, 0.0).sum(axis=1)

        rows.append(
            {
                "group": group,
                "average_weight": float(net_weight.mean()),
                "average_abs_weight": float(abs_weight.mean()),
                "average_long_weight": float(long_weight.mean()),
                "average_short_weight": float(short_weight.mean()),
                "pct_days_nonzero": float((abs_weight > 1e-12).mean()),
            }
        )

    return pd.DataFrame(rows).sort_values(
        "average_abs_weight",
        ascending=False,
    ).reset_index(drop=True)


def _simple_trailing_return_scores(
    ohlcv: pd.DataFrame,
    lookback_days: int = 20,
    reverse: bool = False,
) -> pd.Series:
    prices = ohlcv["adj_close"].sort_index().unstack("ticker")
    trailing = prices.pct_change(lookback_days).shift(1)

    if reverse:
        trailing = -trailing

    stacked = trailing.stack(future_stack=True).dropna().sort_index()
    stacked.index.names = ["date", "ticker"]

    return stacked.rename(
        "simple_20d_reversal" if reverse else "simple_20d_momentum"
    )


def _equal_weight_long_only_summary(
    ohlcv: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
    cost_bps_grid: list[float] | tuple[float, ...],
) -> pd.DataFrame:
    return _equal_weight_summary(
        ohlcv,
        index=index,
        columns=columns,
        cost_bps_grid=cost_bps_grid,
        strategy_name="universe_equal_weight_long_only",
        universe_name=None,
        include_exposure_cols=False,
    )


def monthly_baseline_comparison(
    scores: pd.Series,
    ohlcv: pd.DataFrame,
    long_q: float,
    short_q: float,
    cost_bps_grid: list[float] | tuple[float, ...],
) -> pd.DataFrame:
    selected_daily, selected_summary = backtest_cost_sensitivity(
        scores,
        ohlcv,
        long_q=long_q,
        short_q=short_q,
        cost_bps_grid=cost_bps_grid,
        rebalance_frequency="ME",
    )

    frames = []

    if not selected_summary.empty:
        selected_summary = selected_summary.copy()
        selected_summary.insert(0, "strategy", "selected_model_monthly")
        frames.append(selected_summary)

    weights = _monthly_weight_matrix(scores, long_q, short_q)
    if not weights.empty:
        frames.append(
            _equal_weight_long_only_summary(
                ohlcv,
                index=weights.index,
                columns=weights.columns,
                cost_bps_grid=cost_bps_grid,
            )
        )

    momentum_scores = _simple_trailing_return_scores(
        ohlcv,
        lookback_days=20,
        reverse=False,
    )
    reversal_scores = _simple_trailing_return_scores(
        ohlcv,
        lookback_days=20,
        reverse=True,
    )

    for strategy_name, baseline_scores in [
        ("simple_20d_momentum_monthly", momentum_scores),
        ("simple_20d_reversal_monthly", reversal_scores),
    ]:
        _, summary = backtest_cost_sensitivity(
            baseline_scores,
            ohlcv,
            long_q=long_q,
            short_q=short_q,
            cost_bps_grid=cost_bps_grid,
            rebalance_frequency="ME",
        )

        if not summary.empty:
            summary = summary.copy()
            summary.insert(0, "strategy", strategy_name)
            frames.append(summary)

    columns = [
        "strategy",
        "cost_bps",
        "annualized_return",
        "annualized_volatility",
        "sharpe",
        "max_drawdown",
        "hit_rate",
        "average_daily_turnover",
        "average_daily_gross_return",
        "average_daily_net_return",
        "average_daily_cost",
        "total_cost_drag",
    ]

    if not frames:
        return pd.DataFrame(columns=columns)

    result = pd.concat(frames, ignore_index=True, sort=False)

    return result[columns].sort_values(["strategy", "cost_bps"]).reset_index(drop=True)


def monthly_exposure_diagnostics(
    scores: pd.Series,
    ohlcv: pd.DataFrame,
    long_q: float,
    short_q: float,
    cost_bps_grid: list[float] | tuple[float, ...],
) -> pd.DataFrame:
    daily_by_cost, _ = backtest_cost_sensitivity(
        scores,
        ohlcv,
        long_q=long_q,
        short_q=short_q,
        cost_bps_grid=cost_bps_grid,
        rebalance_frequency="ME",
    )

    weights = _monthly_weight_matrix(scores, long_q, short_q)

    columns = [
        "cost_bps",
        "num_days",
        "strategy_annualized_return",
        "strategy_annualized_volatility",
        "strategy_sharpe",
        "strategy_max_drawdown",
        "strategy_hit_rate",
        "strategy_average_daily_turnover",
        "universe_equal_weight_annualized_return",
        "universe_equal_weight_volatility",
        "universe_equal_weight_sharpe",
        "beta_to_universe_equal_weight",
        "correlation_to_universe_equal_weight",
        "average_long_leg_return",
        "average_short_leg_return",
        "long_short_return_spread",
        "average_gross_exposure",
        "average_net_exposure",
        "average_abs_net_exposure",
        "max_abs_net_exposure",
    ]

    if daily_by_cost.empty or weights.empty:
        return pd.DataFrame(columns=columns)

    fwd = _forward_return_matrix(ohlcv, weights.index, weights.columns)
    universe_ew = _universe_equal_weight_returns(
        ohlcv,
        index=weights.index,
        columns=weights.columns,
    )

    long_leg = weights.where(weights > 0.0, 0.0).mul(fwd).sum(axis=1)
    short_leg = weights.where(weights < 0.0, 0.0).mul(fwd).sum(axis=1)

    gross_exposure = weights.abs().sum(axis=1)
    net_exposure = weights.sum(axis=1)

    ew_metrics = performance_metrics(
        universe_ew,
        pd.Series(0.0, index=universe_ew.index),
        gross_returns=universe_ew,
        costs=pd.Series(0.0, index=universe_ew.index),
    )

    rows = []
    for cost_bps in daily_by_cost.index.get_level_values("cost_bps").unique():
        daily = daily_by_cost.xs(cost_bps, level="cost_bps")
        net = daily["net_return"]

        metrics = performance_metrics(
            net,
            daily["turnover"],
            gross_returns=daily["gross_return"],
            costs=daily["trading_cost"],
        )

        rows.append(
            {
                "cost_bps": float(cost_bps),
                "num_days": int(len(net)),
                "strategy_annualized_return": metrics.get("annualized_return"),
                "strategy_annualized_volatility": metrics.get("annualized_volatility"),
                "strategy_sharpe": metrics.get("sharpe"),
                "strategy_max_drawdown": metrics.get("max_drawdown"),
                "strategy_hit_rate": metrics.get("hit_rate"),
                "strategy_average_daily_turnover": metrics.get("average_daily_turnover"),
                "universe_equal_weight_annualized_return": ew_metrics.get("annualized_return"),
                "universe_equal_weight_volatility": ew_metrics.get("annualized_volatility"),
                "universe_equal_weight_sharpe": ew_metrics.get("sharpe"),
                "beta_to_universe_equal_weight": _safe_beta(net, universe_ew),
                "correlation_to_universe_equal_weight": _safe_corr(net, universe_ew),
                "average_long_leg_return": float(long_leg.reindex(net.index).mean()),
                "average_short_leg_return": float(short_leg.reindex(net.index).mean()),
                "long_short_return_spread": float(
                    long_leg.reindex(net.index).mean()
                    + short_leg.reindex(net.index).mean()
                ),
                "average_gross_exposure": float(gross_exposure.reindex(net.index).mean()),
                "average_net_exposure": float(net_exposure.reindex(net.index).mean()),
                "average_abs_net_exposure": float(net_exposure.reindex(net.index).abs().mean()),
                "max_abs_net_exposure": float(net_exposure.reindex(net.index).abs().max()),
            }
        )

    return pd.DataFrame(rows)[columns].sort_values("cost_bps").reset_index(drop=True)


def run_monthly_exposure_and_baseline_diagnostics(
    scores: pd.Series,
    ohlcv: pd.DataFrame,
    long_q: float,
    short_q: float,
    cost_bps_grid: list[float] | tuple[float, ...],
) -> dict[str, pd.DataFrame]:
    return {
        "monthly_exposure_diagnostics": monthly_exposure_diagnostics(
            scores,
            ohlcv,
            long_q=long_q,
            short_q=short_q,
            cost_bps_grid=cost_bps_grid,
        ),
        "monthly_ticker_exposure": monthly_ticker_exposure(
            scores,
            ohlcv,
            long_q=long_q,
            short_q=short_q,
        ),
        "monthly_group_exposure": monthly_group_exposure(
            scores,
            long_q=long_q,
            short_q=short_q,
        ),
        "monthly_baseline_comparison": monthly_baseline_comparison(
            scores,
            ohlcv,
            long_q=long_q,
            short_q=short_q,
            cost_bps_grid=cost_bps_grid,
        ),
    }


def _contribution_shares(ticker_exposure: pd.DataFrame) -> tuple[float, float]:
    if ticker_exposure.empty or "abs_gross_return_contribution" not in ticker_exposure:
        return 0.0, 0.0

    total = float(ticker_exposure["abs_gross_return_contribution"].sum())
    if total <= 1e-12:
        return 0.0, 0.0

    top5 = float(
        ticker_exposure["abs_gross_return_contribution"]
        .sort_values(ascending=False)
        .head(5)
        .sum()
        / total
    )
    return top5, total


def stage8_ticker_exposure(
    weights: pd.DataFrame,
    ohlcv: pd.DataFrame,
    ticker_groups: dict[str, list[str]],
    universe_name: str = STAGE8_UNIVERSE_NAME,
) -> pd.DataFrame:
    columns = [
        "universe_name",
        "ticker",
        "group",
        "average_weight",
        "average_abs_weight",
        "average_long_weight",
        "average_short_weight",
        "pct_days_long",
        "pct_days_short",
        "pct_days_nonzero",
        "gross_return_contribution",
        "abs_gross_return_contribution",
        "pct_total_abs_contribution",
    ]

    if weights.empty:
        return pd.DataFrame(columns=columns)

    group_map = ticker_to_group_map(ticker_groups)
    fwd = _forward_return_matrix(ohlcv, weights.index, weights.columns)
    contribution = weights.mul(fwd).sum(axis=0)
    total_abs_contribution = float(contribution.abs().sum())

    rows = []
    for ticker in weights.columns:
        w = weights[ticker]
        gross_contribution = float(contribution.get(ticker, 0.0))
        abs_contribution = abs(gross_contribution)
        rows.append(
            {
                "universe_name": universe_name,
                "ticker": ticker,
                "group": group_map.get(ticker, "unmapped"),
                "average_weight": float(w.mean()),
                "average_abs_weight": float(w.abs().mean()),
                "average_long_weight": float(w.where(w > 0.0, 0.0).mean()),
                "average_short_weight": float(w.where(w < 0.0, 0.0).mean()),
                "pct_days_long": float((w > 1e-12).mean()),
                "pct_days_short": float((w < -1e-12).mean()),
                "pct_days_nonzero": float((w.abs() > 1e-12).mean()),
                "gross_return_contribution": gross_contribution,
                "abs_gross_return_contribution": abs_contribution,
                "pct_total_abs_contribution": float(
                    abs_contribution / total_abs_contribution
                    if total_abs_contribution > 1e-12
                    else 0.0
                ),
            }
        )

    return pd.DataFrame(rows)[columns].sort_values(
        "average_abs_weight",
        ascending=False,
    ).reset_index(drop=True)


def stage8_group_exposure(
    weights: pd.DataFrame,
    ohlcv: pd.DataFrame,
    ticker_groups: dict[str, list[str]],
    universe_name: str = STAGE8_UNIVERSE_NAME,
) -> pd.DataFrame:
    columns = [
        "universe_name",
        "group",
        "num_tickers_requested",
        "num_tickers_available",
        "average_weight",
        "average_abs_weight",
        "average_long_weight",
        "average_short_weight",
        "pct_days_nonzero",
        "gross_return_contribution",
        "abs_gross_return_contribution",
        "pct_total_abs_contribution",
    ]

    if weights.empty:
        return pd.DataFrame(columns=columns)

    fwd = _forward_return_matrix(ohlcv, weights.index, weights.columns)
    ticker_contribution = weights.mul(fwd).sum(axis=0)
    total_abs_contribution = float(ticker_contribution.abs().sum())

    rows = []
    for group, requested_tickers in ticker_groups.items():
        members = [ticker for ticker in requested_tickers if ticker in weights.columns]
        if members:
            group_weights = weights[members]
            net_weight = group_weights.sum(axis=1)
            abs_weight = group_weights.abs().sum(axis=1)
            long_weight = group_weights.where(group_weights > 0.0, 0.0).sum(axis=1)
            short_weight = group_weights.where(group_weights < 0.0, 0.0).sum(axis=1)
            gross_contribution = float(ticker_contribution.reindex(members).fillna(0.0).sum())
            abs_contribution = float(ticker_contribution.reindex(members).fillna(0.0).abs().sum())
            row = {
                "universe_name": universe_name,
                "group": group,
                "num_tickers_requested": int(len(requested_tickers)),
                "num_tickers_available": int(len(members)),
                "average_weight": float(net_weight.mean()),
                "average_abs_weight": float(abs_weight.mean()),
                "average_long_weight": float(long_weight.mean()),
                "average_short_weight": float(short_weight.mean()),
                "pct_days_nonzero": float((abs_weight > 1e-12).mean()),
                "gross_return_contribution": gross_contribution,
                "abs_gross_return_contribution": abs_contribution,
                "pct_total_abs_contribution": float(
                    abs_contribution / total_abs_contribution
                    if total_abs_contribution > 1e-12
                    else 0.0
                ),
            }
        else:
            row = {
                "universe_name": universe_name,
                "group": group,
                "num_tickers_requested": int(len(requested_tickers)),
                "num_tickers_available": 0,
                "average_weight": 0.0,
                "average_abs_weight": 0.0,
                "average_long_weight": 0.0,
                "average_short_weight": 0.0,
                "pct_days_nonzero": 0.0,
                "gross_return_contribution": 0.0,
                "abs_gross_return_contribution": 0.0,
                "pct_total_abs_contribution": 0.0,
            }
        rows.append(row)

    return pd.DataFrame(rows)[columns].sort_values(
        "pct_total_abs_contribution",
        ascending=False,
    ).reset_index(drop=True)


def make_group_neutral_monthly_weights(
    scores: pd.Series,
    ticker_groups: dict[str, list[str]],
    long_q: float = 0.8,
    short_q: float = 0.2,
    min_group_tickers: int = 4,
) -> tuple[pd.DataFrame, list[str]]:
    scores = scores.dropna().sort_index()
    if scores.empty:
        return pd.DataFrame(), []

    all_dates = pd.DatetimeIndex(
        sorted(pd.unique(scores.index.get_level_values("date"))),
        name="date",
    )
    rebalance_dates = _period_end_rebalance_dates(all_dates, "ME")
    available_tickers = set(scores.index.get_level_values("ticker"))
    skipped_groups = set()
    rebalance_rows: list[tuple[pd.Timestamp, pd.Series]] = []

    for date in rebalance_dates:
        try:
            day_scores = scores.xs(date, level="date")
        except KeyError:
            continue

        active_group_weights = []
        for group, requested_tickers in ticker_groups.items():
            members = [
                ticker
                for ticker in requested_tickers
                if ticker in available_tickers and ticker in day_scores.index
            ]
            if len(members) < min_group_tickers:
                skipped_groups.add(group)
                continue

            group_scores = day_scores.reindex(members).dropna()
            if len(group_scores) < min_group_tickers:
                skipped_groups.add(group)
                continue

            lo = group_scores.quantile(short_q)
            hi = group_scores.quantile(long_q)
            longs = list(group_scores[group_scores >= hi].index)
            shorts = list(group_scores[group_scores <= lo].index)
            if not longs or not shorts:
                skipped_groups.add(group)
                continue

            group_weights = pd.Series(0.0, index=group_scores.index, dtype=float)
            group_weights.loc[longs] = 1.0 / len(longs)
            group_weights.loc[shorts] = -1.0 / len(shorts)
            active_group_weights.append(group_weights)

        if not active_group_weights:
            continue

        scale = 1.0 / len(active_group_weights)
        day_weight = pd.concat(active_group_weights).groupby(level=0).sum() * scale
        rebalance_rows.append((pd.Timestamp(date), day_weight))

    if not rebalance_rows:
        return pd.DataFrame(), sorted(skipped_groups)

    rebalanced = pd.DataFrame([row for _, row in rebalance_rows]).fillna(0.0)
    rebalanced.index = pd.DatetimeIndex([date for date, _ in rebalance_rows], name="date")
    expanded = rebalanced.reindex(all_dates).ffill().fillna(0.0)
    expanded.index.name = "date"
    return expanded.sort_index(), sorted(skipped_groups)


def _stage8_strategy_summary_from_daily(
    daily_by_cost: pd.DataFrame,
    strategy: str,
    universe_name: str,
    universe_ew: pd.Series,
) -> pd.DataFrame:
    rows = []
    if daily_by_cost.empty:
        return pd.DataFrame()

    for cost_bps in daily_by_cost.index.get_level_values("cost_bps").unique():
        daily = daily_by_cost.xs(cost_bps, level="cost_bps")
        net = daily["net_return"]
        metrics = performance_metrics(
            net,
            daily["turnover"],
            gross_returns=daily["gross_return"],
            costs=daily["trading_cost"],
        )
        row = {
            "strategy": strategy,
            "universe_name": universe_name,
            "cost_bps": float(cost_bps),
            "num_days": int(len(net)),
        }
        row.update(metrics)
        row["beta_to_universe_equal_weight"] = _safe_beta(net, universe_ew)
        row["correlation_to_universe_equal_weight"] = _safe_corr(net, universe_ew)
        rows.append(row)

    return pd.DataFrame(rows)


def stage8_baseline_comparison(
    scores: pd.Series,
    ohlcv: pd.DataFrame,
    long_q: float,
    short_q: float,
    cost_bps_grid: list[float] | tuple[float, ...],
    universe_name: str = STAGE8_UNIVERSE_NAME,
) -> pd.DataFrame:
    columns = [
        "strategy",
        "universe_name",
        "cost_bps",
        "num_days",
        "annualized_return",
        "annualized_volatility",
        "sharpe",
        "max_drawdown",
        "hit_rate",
        "average_daily_turnover",
        "average_daily_gross_return",
        "average_daily_net_return",
        "average_daily_cost",
        "total_cost_drag",
        "beta_to_universe_equal_weight",
        "correlation_to_universe_equal_weight",
    ]

    baseline_score_map = {
        "simple_20d_momentum_monthly_broader_universe": _simple_trailing_return_scores(
            ohlcv,
            lookback_days=20,
            reverse=False,
        ),
        "simple_20d_reversal_monthly_broader_universe": _simple_trailing_return_scores(
            ohlcv,
            lookback_days=20,
            reverse=True,
        ),
    }

    # Compare every Stage 8 baseline on the same out-of-sample date/ticker
    # window as the selected walk-forward model. Without this restriction,
    # price-only baselines can use the full OHLCV history while the selected
    # model only has prediction dates, which makes num_days and performance
    # metrics non-comparable.
    common_index = scores.dropna().index
    for baseline_scores in baseline_score_map.values():
        common_index = common_index.intersection(baseline_scores.dropna().index)

    comparable_scores = scores.reindex(common_index).dropna()
    if comparable_scores.empty:
        return pd.DataFrame(columns=columns)

    weights = _monthly_weight_matrix(comparable_scores, long_q, short_q)
    if weights.empty:
        return pd.DataFrame(columns=columns)

    universe_ew = _universe_equal_weight_returns(ohlcv, weights.index, weights.columns)
    frames = []

    selected_daily, _ = backtest_cost_sensitivity(
        comparable_scores,
        ohlcv,
        long_q=long_q,
        short_q=short_q,
        cost_bps_grid=cost_bps_grid,
        rebalance_frequency="ME",
    )
    frames.append(
        _stage8_strategy_summary_from_daily(
            selected_daily,
            strategy="selected_model_monthly_broader_universe",
            universe_name=universe_name,
            universe_ew=universe_ew,
        )
    )

    frames.append(
        _equal_weight_summary(
            ohlcv,
            index=weights.index,
            columns=weights.columns,
            cost_bps_grid=cost_bps_grid,
            strategy_name="universe_equal_weight_long_only_broader_universe",
            universe_name=universe_name,
            include_exposure_cols=True,
        )
    )

    for strategy_name, baseline_scores in baseline_score_map.items():
        comparable_baseline_scores = baseline_scores.reindex(common_index).dropna()
        daily_by_cost, _ = backtest_cost_sensitivity(
            comparable_baseline_scores,
            ohlcv,
            long_q=long_q,
            short_q=short_q,
            cost_bps_grid=cost_bps_grid,
            rebalance_frequency="ME",
        )
        if not daily_by_cost.empty:
            frames.append(
                _stage8_strategy_summary_from_daily(
                    daily_by_cost,
                    strategy=strategy_name,
                    universe_name=universe_name,
                    universe_ew=universe_ew,
                )
            )

    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame(columns=columns)

    result = pd.concat(frames, ignore_index=True, sort=False)
    return result.reindex(columns=columns).sort_values(["strategy", "cost_bps"]).reset_index(drop=True)

def stage8_universe_robustness(
    scores: pd.Series,
    ohlcv: pd.DataFrame,
    long_q: float,
    short_q: float,
    cost_bps_grid: list[float] | tuple[float, ...],
    requested_tickers: list[str],
    missing_tickers: list[str],
    ticker_groups: dict[str, list[str]],
    universe_name: str = STAGE8_UNIVERSE_NAME,
) -> pd.DataFrame:
    columns = [
        "universe_name",
        "num_requested_tickers",
        "num_available_tickers",
        "num_missing_tickers",
        "missing_tickers",
        "cost_bps",
        "num_days",
        "annualized_return",
        "annualized_volatility",
        "sharpe",
        "max_drawdown",
        "hit_rate",
        "average_daily_turnover",
        "average_daily_gross_return",
        "average_daily_net_return",
        "average_daily_cost",
        "total_cost_drag",
        "universe_equal_weight_annualized_return",
        "universe_equal_weight_volatility",
        "universe_equal_weight_sharpe",
        "beta_to_universe_equal_weight",
        "correlation_to_universe_equal_weight",
        "average_gross_exposure",
        "average_net_exposure",
        "average_abs_net_exposure",
        "max_abs_net_exposure",
        "top_5_ticker_abs_contribution_share",
        "mega_cap_tech_average_abs_weight",
    ]

    weights = _monthly_weight_matrix(scores, long_q, short_q)
    if weights.empty:
        return pd.DataFrame(columns=columns)

    daily_by_cost, _ = backtest_cost_sensitivity(
        scores,
        ohlcv,
        long_q=long_q,
        short_q=short_q,
        cost_bps_grid=cost_bps_grid,
        rebalance_frequency="ME",
    )
    if daily_by_cost.empty:
        return pd.DataFrame(columns=columns)

    universe_ew = _universe_equal_weight_returns(ohlcv, weights.index, weights.columns)
    ew_metrics = performance_metrics(
        universe_ew,
        pd.Series(0.0, index=universe_ew.index),
        gross_returns=universe_ew,
        costs=pd.Series(0.0, index=universe_ew.index),
    )
    gross_exposure = weights.abs().sum(axis=1)
    net_exposure = weights.sum(axis=1)

    ticker_exposure = stage8_ticker_exposure(weights, ohlcv, ticker_groups, universe_name)
    top5_share, _ = _contribution_shares(ticker_exposure)
    group_exposure = stage8_group_exposure(weights, ohlcv, ticker_groups, universe_name)
    mega_rows = group_exposure[group_exposure["group"] == "mega_cap_tech"] if not group_exposure.empty else pd.DataFrame()
    mega_abs_weight = float(mega_rows["average_abs_weight"].iloc[0]) if not mega_rows.empty else 0.0

    available_tickers = sorted(set(ohlcv.index.get_level_values("ticker")))
    rows = []
    for cost_bps in daily_by_cost.index.get_level_values("cost_bps").unique():
        daily = daily_by_cost.xs(cost_bps, level="cost_bps")
        net = daily["net_return"]
        metrics = performance_metrics(
            net,
            daily["turnover"],
            gross_returns=daily["gross_return"],
            costs=daily["trading_cost"],
        )
        row = {
            "universe_name": universe_name,
            "num_requested_tickers": int(len(requested_tickers)),
            "num_available_tickers": int(len(available_tickers)),
            "num_missing_tickers": int(len(missing_tickers)),
            "missing_tickers": ",".join(missing_tickers),
            "cost_bps": float(cost_bps),
            "num_days": int(len(net)),
            "annualized_return": metrics.get("annualized_return"),
            "annualized_volatility": metrics.get("annualized_volatility"),
            "sharpe": metrics.get("sharpe"),
            "max_drawdown": metrics.get("max_drawdown"),
            "hit_rate": metrics.get("hit_rate"),
            "average_daily_turnover": metrics.get("average_daily_turnover"),
            "average_daily_gross_return": metrics.get("average_daily_gross_return"),
            "average_daily_net_return": metrics.get("average_daily_net_return"),
            "average_daily_cost": metrics.get("average_daily_cost"),
            "total_cost_drag": metrics.get("total_cost_drag"),
            "universe_equal_weight_annualized_return": ew_metrics.get("annualized_return"),
            "universe_equal_weight_volatility": ew_metrics.get("annualized_volatility"),
            "universe_equal_weight_sharpe": ew_metrics.get("sharpe"),
            "beta_to_universe_equal_weight": _safe_beta(net, universe_ew),
            "correlation_to_universe_equal_weight": _safe_corr(net, universe_ew),
            "average_gross_exposure": float(gross_exposure.reindex(net.index).mean()),
            "average_net_exposure": float(net_exposure.reindex(net.index).mean()),
            "average_abs_net_exposure": float(net_exposure.reindex(net.index).abs().mean()),
            "max_abs_net_exposure": float(net_exposure.reindex(net.index).abs().max()),
            "top_5_ticker_abs_contribution_share": top5_share,
            "mega_cap_tech_average_abs_weight": mega_abs_weight,
        }
        rows.append(row)

    return pd.DataFrame(rows).reindex(columns=columns).sort_values("cost_bps").reset_index(drop=True)


def stage8_group_neutral_comparison(
    scores: pd.Series,
    ohlcv: pd.DataFrame,
    long_q: float,
    short_q: float,
    cost_bps_grid: list[float] | tuple[float, ...],
    ticker_groups: dict[str, list[str]],
    universe_name: str = STAGE8_UNIVERSE_NAME,
) -> pd.DataFrame:
    columns = [
        "strategy",
        "universe_name",
        "cost_bps",
        "num_days",
        "annualized_return",
        "annualized_volatility",
        "sharpe",
        "max_drawdown",
        "hit_rate",
        "average_daily_turnover",
        "average_daily_gross_return",
        "average_daily_net_return",
        "average_daily_cost",
        "total_cost_drag",
        "beta_to_universe_equal_weight",
        "correlation_to_universe_equal_weight",
        "average_abs_net_exposure",
        "top_5_ticker_abs_contribution_share",
        "mega_cap_tech_average_abs_weight",
    ]

    selected_weights = _monthly_weight_matrix(scores, long_q, short_q)
    if selected_weights.empty:
        return pd.DataFrame(columns=columns)

    universe_ew = _universe_equal_weight_returns(ohlcv, selected_weights.index, selected_weights.columns)
    frames = []

    selected_daily, _ = backtest_cost_sensitivity(
        scores,
        ohlcv,
        long_q=long_q,
        short_q=short_q,
        cost_bps_grid=cost_bps_grid,
        rebalance_frequency="ME",
    )
    selected_summary = _stage8_strategy_summary_from_daily(
        selected_daily,
        strategy="selected_model_monthly_broader_universe",
        universe_name=universe_name,
        universe_ew=universe_ew,
    )

    group_neutral_weights, _ = make_group_neutral_monthly_weights(
        scores,
        ticker_groups=ticker_groups,
        long_q=long_q,
        short_q=short_q,
    )
    group_neutral_daily, _ = _portfolio_daily_from_weights(
        group_neutral_weights,
        ohlcv,
        cost_bps_grid=cost_bps_grid,
    )
    group_neutral_summary = _stage8_strategy_summary_from_daily(
        group_neutral_daily,
        strategy="selected_model_monthly_group_neutral_broader_universe",
        universe_name=universe_name,
        universe_ew=universe_ew,
    )

    equal_summary = _equal_weight_summary(
        ohlcv,
        index=selected_weights.index,
        columns=selected_weights.columns,
        cost_bps_grid=cost_bps_grid,
        strategy_name="universe_equal_weight_long_only_broader_universe",
        universe_name=universe_name,
        include_exposure_cols=True,
    )

    for summary, weights in [
        (selected_summary, selected_weights),
        (group_neutral_summary, group_neutral_weights),
    ]:
        if summary.empty or weights.empty:
            continue
        ticker_exposure = stage8_ticker_exposure(weights, ohlcv, ticker_groups, universe_name)
        group_exposure = stage8_group_exposure(weights, ohlcv, ticker_groups, universe_name)
        top5_share, _ = _contribution_shares(ticker_exposure)
        mega_rows = group_exposure[group_exposure["group"] == "mega_cap_tech"] if not group_exposure.empty else pd.DataFrame()
        mega_abs_weight = float(mega_rows["average_abs_weight"].iloc[0]) if not mega_rows.empty else 0.0
        net_exposure = weights.sum(axis=1)
        enriched = summary.copy()
        enriched["average_abs_net_exposure"] = float(net_exposure.abs().mean())
        enriched["top_5_ticker_abs_contribution_share"] = top5_share
        enriched["mega_cap_tech_average_abs_weight"] = mega_abs_weight
        frames.append(enriched)

    if not equal_summary.empty:
        equal_summary = equal_summary.copy()
        equal_summary["num_days"] = len(universe_ew)
        equal_summary["average_abs_net_exposure"] = 1.0
        equal_summary["top_5_ticker_abs_contribution_share"] = 0.0
        equal_summary["mega_cap_tech_average_abs_weight"] = 0.0
        frames.append(equal_summary)

    frames = [frame for frame in frames if frame is not None and not frame.empty]
    if not frames:
        return pd.DataFrame(columns=columns)

    result = pd.concat(frames, ignore_index=True, sort=False)
    return result.reindex(columns=columns).sort_values(["strategy", "cost_bps"]).reset_index(drop=True)


def run_stage8_universe_and_exposure_robustness(
    scores: pd.Series,
    ohlcv: pd.DataFrame,
    long_q: float,
    short_q: float,
    cost_bps_grid: list[float] | tuple[float, ...],
    requested_tickers: list[str],
    missing_tickers: list[str] | None = None,
    ticker_groups: dict[str, list[str]] | None = None,
    universe_name: str = STAGE8_UNIVERSE_NAME,
) -> dict[str, pd.DataFrame]:
    if ticker_groups is None:
        ticker_groups = STAGE8_TICKER_GROUPS
    if missing_tickers is None:
        available = set(ohlcv.index.get_level_values("ticker"))
        missing_tickers = [ticker for ticker in requested_tickers if ticker not in available]

    weights = _monthly_weight_matrix(scores, long_q, short_q)

    return {
        "stage8_universe_robustness": stage8_universe_robustness(
            scores,
            ohlcv,
            long_q=long_q,
            short_q=short_q,
            cost_bps_grid=cost_bps_grid,
            requested_tickers=requested_tickers,
            missing_tickers=missing_tickers,
            ticker_groups=ticker_groups,
            universe_name=universe_name,
        ),
        "stage8_baseline_comparison": stage8_baseline_comparison(
            scores,
            ohlcv,
            long_q=long_q,
            short_q=short_q,
            cost_bps_grid=cost_bps_grid,
            universe_name=universe_name,
        ),
        "stage8_group_exposure": stage8_group_exposure(
            weights,
            ohlcv,
            ticker_groups=ticker_groups,
            universe_name=universe_name,
        ),
        "stage8_ticker_exposure": stage8_ticker_exposure(
            weights,
            ohlcv,
            ticker_groups=ticker_groups,
            universe_name=universe_name,
        ),
        "stage8_group_neutral_comparison": stage8_group_neutral_comparison(
            scores,
            ohlcv,
            long_q=long_q,
            short_q=short_q,
            cost_bps_grid=cost_bps_grid,
            ticker_groups=ticker_groups,
            universe_name=universe_name,
        ),
    }
