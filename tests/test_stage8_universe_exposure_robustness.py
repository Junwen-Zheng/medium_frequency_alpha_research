import pandas as pd
import yaml

from src.exposure import (
    STAGE8_TICKER_GROUPS,
    flatten_ticker_groups,
    run_stage8_universe_and_exposure_robustness,
)
from src.reporting import write_report


def _stage8_scores_and_prices():
    dates = pd.bdate_range("2024-01-01", periods=120)
    tickers = flatten_ticker_groups(STAGE8_TICKER_GROUPS)

    score_rows = []
    price_rows = []
    for i, date in enumerate(dates):
        for j, ticker in enumerate(tickers):
            score_rows.append((date, ticker, float(((j * 3) + i) % len(tickers))))
            base = 50.0 + 2.0 * j
            drift = 0.00015 * ((j % 9) - 4)
            seasonal = 0.00005 * ((i + j) % 5)
            price = base * ((1.0 + drift + seasonal) ** i)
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


def test_stage8_broader_universe_config_is_larger_than_default():
    config = yaml.safe_load(open("config/default.yaml"))
    default_tickers = config["universe"]["tickers"]
    stage8_groups = config["stage8_universe_robustness"]["ticker_groups"]
    stage8_tickers = flatten_ticker_groups(stage8_groups)

    assert len(stage8_tickers) > len(default_tickers)
    assert "mega_cap_tech" in stage8_groups
    assert "financials" in stage8_groups


def test_stage8_diagnostics_outputs_are_non_empty_and_have_expected_keys():
    scores, ohlcv, tickers = _stage8_scores_and_prices()

    outputs = run_stage8_universe_and_exposure_robustness(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 5, 10, 25],
        requested_tickers=tickers,
        missing_tickers=[],
        ticker_groups=STAGE8_TICKER_GROUPS,
    )

    assert set(outputs) == {
        "stage8_universe_robustness",
        "stage8_baseline_comparison",
        "stage8_group_exposure",
        "stage8_ticker_exposure",
        "stage8_group_neutral_comparison",
    }
    for frame in outputs.values():
        assert not frame.empty


def test_stage8_baseline_comparison_includes_strategies_and_costs():
    scores, ohlcv, tickers = _stage8_scores_and_prices()

    baseline = run_stage8_universe_and_exposure_robustness(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 5, 10, 25],
        requested_tickers=tickers,
        missing_tickers=[],
        ticker_groups=STAGE8_TICKER_GROUPS,
    )["stage8_baseline_comparison"]

    expected_strategies = {
        "selected_model_monthly_broader_universe",
        "universe_equal_weight_long_only_broader_universe",
        "simple_20d_momentum_monthly_broader_universe",
        "simple_20d_reversal_monthly_broader_universe",
    }
    assert expected_strategies.issubset(set(baseline["strategy"]))
    assert set(baseline["cost_bps"]) == {0.0, 5.0, 10.0, 25.0}

    comparable = baseline[baseline["strategy"].isin(expected_strategies)]
    assert comparable.groupby("strategy")["num_days"].nunique().eq(1).all()
    assert comparable.groupby("strategy")["num_days"].first().nunique() == 1


def test_stage8_exposure_outputs_include_required_columns():
    scores, ohlcv, tickers = _stage8_scores_and_prices()
    outputs = run_stage8_universe_and_exposure_robustness(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 5],
        requested_tickers=tickers,
        missing_tickers=[],
        ticker_groups=STAGE8_TICKER_GROUPS,
    )

    ticker_exposure = outputs["stage8_ticker_exposure"]
    group_exposure = outputs["stage8_group_exposure"]
    group_neutral = outputs["stage8_group_neutral_comparison"]

    assert {"ticker", "group"}.issubset(ticker_exposure.columns)
    assert "pct_total_abs_contribution" in group_exposure.columns
    assert (
        "selected_model_monthly_group_neutral_broader_universe"
        in set(group_neutral["strategy"])
    )


def test_report_includes_stage8_section_and_tables(tmp_path):
    scores, ohlcv, tickers = _stage8_scores_and_prices()
    outputs = run_stage8_universe_and_exposure_robustness(
        scores,
        ohlcv,
        long_q=0.8,
        short_q=0.2,
        cost_bps_grid=[0, 5],
        requested_tickers=tickers,
        missing_tickers=[],
        ticker_groups=STAGE8_TICKER_GROUPS,
    )
    report_path = tmp_path / "generated.md"

    write_report(
        path=report_path,
        title="Test Report",
        data_quality={"rows": 100},
        validation_summaries={},
        test_summaries={},
        backtest_metrics={},
        decay_table=pd.DataFrame(),
        stage8_universe_robustness=outputs["stage8_universe_robustness"],
        stage8_baseline_comparison=outputs["stage8_baseline_comparison"],
        stage8_group_exposure=outputs["stage8_group_exposure"],
        stage8_ticker_exposure=outputs["stage8_ticker_exposure"],
        stage8_group_neutral_comparison=outputs["stage8_group_neutral_comparison"],
    )

    text = report_path.read_text()
    assert "Stage 8: Universe and exposure robustness" in text
    assert "selected_model_monthly_group_neutral_broader_universe" in text
