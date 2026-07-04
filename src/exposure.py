from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import (
    _forward_1d_returns,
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

        row = {"strategy": "universe_equal_weight_long_only", "cost_bps": cost_bps}
        row.update(metrics)
        rows.append(row)

    return pd.DataFrame(rows)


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
