import pandas as pd

from src.exposure import run_monthly_exposure_and_baseline_diagnostics


def _scores_and_prices():
    dates = pd.bdate_range("2024-01-01", periods=90)
    tickers = [
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "META",
        "GOOGL",
        "TSLA",
        "JPM",
        "XOM",
        "UNH",
        "AVGO",
        "COST",
        "HD",
        "MA",
        "V",
    ]

    score_rows = []
    price_rows = []

    for i, date in enumerate(dates):
        for j, ticker in enumerate(tickers):
            score_rows.append((date, ticker, float((j + i) % len(tickers))))

            base = 100.0 + 3.0 * j
            drift = 0.0005 * (j - 7)
            price = base * ((1.0 + drift) ** i)
            price_rows.append((date, ticker, price))

    score_index = pd.MultiIndex.from_tuples(
        [(date, ticker) for date, ticker, _ in score_rows],
        names=["date", "ticker"],
    )
    scores = pd.Series(
        [value for _, _, value in score_rows],
        index=score_index,
        name="score",
    )

    price_index = pd.MultiIndex.from_tuples(
        [(date, ticker) for date, ticker, _ in price_rows],
        names=["date", "ticker"],
    )
    ohlcv = pd.DataFrame(
        {"adj_close": [value for _, _, value in price_rows]},
        index=price_index,
    )

    return scores, ohlcv, tickers


def test_stage7c_outputs_are_non_empty_and_have_expected_keys():
    scores, ohlcv, _ = _scores_and_prices()

    outputs = run_monthly_exposure_and_baseline_diagnostics(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 5, 10, 25],
    )

    assert set(outputs) == {
        "monthly_exposure_diagnostics",
        "monthly_ticker_exposure",
        "monthly_group_exposure",
        "monthly_baseline_comparison",
    }

    for frame in outputs.values():
        assert not frame.empty


def test_ticker_and_group_exposure_include_expected_members():
    scores, ohlcv, tickers = _scores_and_prices()

    outputs = run_monthly_exposure_and_baseline_diagnostics(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 10],
    )

    ticker_exposure = outputs["monthly_ticker_exposure"]
    group_exposure = outputs["monthly_group_exposure"]

    assert set(ticker_exposure["ticker"]) == set(tickers)
    assert "mega_cap_tech" in set(group_exposure["group"])


def test_baseline_comparison_includes_expected_strategies_and_costs():
    scores, ohlcv, _ = _scores_and_prices()

    outputs = run_monthly_exposure_and_baseline_diagnostics(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 5, 10, 25],
    )

    baseline = outputs["monthly_baseline_comparison"]

    assert {
        "selected_model_monthly",
        "universe_equal_weight_long_only",
        "simple_20d_momentum_monthly",
        "simple_20d_reversal_monthly",
    }.issubset(set(baseline["strategy"]))

    assert set(baseline["cost_bps"]) == {0.0, 5.0, 10.0, 25.0}
