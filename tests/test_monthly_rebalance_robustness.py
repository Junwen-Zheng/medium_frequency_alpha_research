import pandas as pd

from src.backtest import backtest_monthly_rebalance_robustness


def _monthly_scores_and_prices():
    dates = pd.bdate_range("2024-01-01", periods=90)
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]

    score_rows = []
    price_rows = []

    for i, date in enumerate(dates):
        for j, ticker in enumerate(tickers):
            score_rows.append((date, ticker, float((j + i) % len(tickers))))

            base = 100.0 + 5.0 * j
            drift = 0.001 * (j - 2)
            price = base * ((1.0 + drift) ** i)
            price_rows.append((date, ticker, price))

    score_index = pd.MultiIndex.from_tuples(
        [(d, t) for d, t, _ in score_rows],
        names=["date", "ticker"],
    )
    scores = pd.Series([x for _, _, x in score_rows], index=score_index, name="score")

    price_index = pd.MultiIndex.from_tuples(
        [(d, t) for d, t, _ in price_rows],
        names=["date", "ticker"],
    )
    ohlcv = pd.DataFrame(
        {"adj_close": [x for _, _, x in price_rows]},
        index=price_index,
    )

    return scores, ohlcv


def test_monthly_rebalance_robustness_outputs_required_periods_and_costs():
    scores, ohlcv = _monthly_scores_and_prices()

    robustness = backtest_monthly_rebalance_robustness(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 5, 10, 25],
        min_period_days=20,
    )

    assert not robustness.empty
    assert set(robustness["cost_bps"]) == {0.0, 5.0, 10.0, 25.0}
    assert "full_sample" in set(robustness["period_type"])
    assert "first_half" in set(robustness["period"])
    assert "second_half" in set(robustness["period"])
    assert "calendar_year" in set(robustness["period_type"])


def test_monthly_rebalance_robustness_has_requested_columns():
    scores, ohlcv = _monthly_scores_and_prices()

    robustness = backtest_monthly_rebalance_robustness(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 10],
        min_period_days=20,
    )

    expected_columns = [
        "period_type",
        "period",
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
    ]

    assert robustness.columns.tolist() == expected_columns
    assert (robustness["num_days"] > 0).all()
