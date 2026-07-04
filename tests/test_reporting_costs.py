import pandas as pd

from src.reporting import write_report


def test_generated_report_includes_transaction_cost_sensitivity(tmp_path):
    report_path = tmp_path / "generated.md"

    cost_sensitivity = pd.DataFrame(
        [
            {
                "cost_bps": 0.0,
                "annualized_return": 0.01,
                "average_daily_turnover": 0.5,
            },
            {
                "cost_bps": 25.0,
                "annualized_return": -0.02,
                "average_daily_turnover": 0.5,
            },
        ]
    )

    write_report(
        report_path,
        title="Toy Report",
        data_quality={},
        validation_summaries={},
        test_summaries={},
        backtest_metrics={"selected_model": "mock"},
        decay_table=pd.DataFrame(),
        cost_sensitivity=cost_sensitivity,
    )

    text = report_path.read_text()

    assert "## Transaction-cost sensitivity" in text
    assert "cost_bps" in text
    assert "25" in text
    assert "average_daily_turnover" in text


def test_generated_report_includes_rebalance_frequency_sensitivity(tmp_path):
    report_path = tmp_path / "generated_rebalance.md"

    rebalance_frequency_sensitivity = pd.DataFrame(
        [
            {
                "rebalance_frequency": "daily",
                "cost_bps": 10.0,
                "net_sharpe": 0.1,
                "average_daily_turnover": 0.7,
            },
            {
                "rebalance_frequency": "weekly",
                "cost_bps": 10.0,
                "net_sharpe": 0.2,
                "average_daily_turnover": 0.3,
            },
        ]
    )

    write_report(
        report_path,
        title="Toy Report",
        data_quality={},
        validation_summaries={},
        test_summaries={},
        backtest_metrics={"selected_model": "mock"},
        decay_table=pd.DataFrame(),
        rebalance_frequency_sensitivity=rebalance_frequency_sensitivity,
    )

    text = report_path.read_text()

    assert "## Rebalance-frequency sensitivity" in text
    assert "rebalance_frequency" in text
    assert "weekly" in text
    assert "net_sharpe" in text


def test_generated_report_includes_monthly_rebalance_robustness(tmp_path):
    report_path = tmp_path / "generated_monthly_robustness.md"

    monthly_rebalance_robustness = pd.DataFrame(
        [
            {
                "period_type": "full_sample",
                "period": "full_sample",
                "cost_bps": 10.0,
                "sharpe": 0.8,
                "average_daily_turnover": 0.1,
            },
            {
                "period_type": "split_half",
                "period": "first_half",
                "cost_bps": 10.0,
                "sharpe": 0.5,
                "average_daily_turnover": 0.1,
            },
        ]
    )

    write_report(
        report_path,
        title="Toy Report",
        data_quality={},
        validation_summaries={},
        test_summaries={},
        backtest_metrics={"selected_model": "mock"},
        decay_table=pd.DataFrame(),
        monthly_rebalance_robustness=monthly_rebalance_robustness,
    )

    text = report_path.read_text()

    assert "## Monthly rebalance robustness" in text
    assert "full_sample" in text
    assert "first_half" in text
    assert "average_daily_turnover" in text


def test_generated_report_includes_stage7c_exposure_baseline_diagnostics(tmp_path):
    report_path = tmp_path / "generated_stage7c.md"

    monthly_exposure_diagnostics = pd.DataFrame(
        [
            {
                "cost_bps": 10.0,
                "strategy_sharpe": 0.8,
                "beta_to_universe_equal_weight": 0.2,
            }
        ]
    )
    monthly_ticker_exposure = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "average_abs_weight": 0.1,
            }
        ]
    )
    monthly_group_exposure = pd.DataFrame(
        [
            {
                "group": "mega_cap_tech",
                "average_abs_weight": 0.3,
            }
        ]
    )
    monthly_baseline_comparison = pd.DataFrame(
        [
            {
                "strategy": "selected_model_monthly",
                "cost_bps": 10.0,
                "sharpe": 0.8,
            }
        ]
    )

    write_report(
        report_path,
        title="Toy Report",
        data_quality={},
        validation_summaries={},
        test_summaries={},
        backtest_metrics={"selected_model": "mock"},
        decay_table=pd.DataFrame(),
        monthly_exposure_diagnostics=monthly_exposure_diagnostics,
        monthly_ticker_exposure=monthly_ticker_exposure,
        monthly_group_exposure=monthly_group_exposure,
        monthly_baseline_comparison=monthly_baseline_comparison,
    )

    text = report_path.read_text()

    assert "## Stage 7C: Exposure and baseline diagnostics" in text
    assert "mega_cap_tech" in text
    assert "selected_model_monthly" in text
    assert "beta_to_universe_equal_weight" in text
