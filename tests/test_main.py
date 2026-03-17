from pathlib import Path

import pandas as pd

from epcmbot.main import persist_run_artifacts, render_markdown_summary, render_summary


def _sample_payload() -> dict:
    return {
        "run_config": {
            "input": "tests/fixtures/binance/roseusdt_20240115_1s.csv",
            "threshold": 0.0,
            "train_window": 120,
            "test_window": 30,
            "purge_window": 3,
            "optuna_trials": 1,
        },
        "dataset": {
            "raw_rows": 100,
            "feature_rows": 90,
            "prediction_rows": 30,
            "symbols": ["ROSEUSDT"],
        },
        "metrics": {
            "taker": {
                "annualized_compound_return": 0.1,
                "annualized_standard_deviation": 0.2,
                "sharpe_ratio": 0.5,
                "max_drawdown": 0.3,
                "max_loss_duration_years": 0.01,
                "p_value": 0.04,
            },
            "maker": {
                "annualized_compound_return": 0.05,
                "annualized_standard_deviation": 0.3,
                "sharpe_ratio": 0.2,
                "max_drawdown": 0.35,
                "max_loss_duration_years": 0.02,
                "p_value": 0.2,
            },
            "combined": {
                "annualized_compound_return": 0.08,
                "annualized_standard_deviation": 0.22,
                "sharpe_ratio": 0.36,
                "max_drawdown": 0.25,
                "max_loss_duration_years": 0.015,
                "p_value": 0.08,
            },
        },
        "fold_results": [
            {
                "fold_id": 1,
                "train_size": 120,
                "test_size": 30,
                "gmadl_score": 0.001,
                "r2_score": 0.02,
                "selected_params": {"depth": 4},
            }
        ],
        "shap": {
            "top_feature": "order_flow_imbalance",
            "top_importance": [{"feature": "order_flow_imbalance", "mean_abs_shap": 0.12}],
        },
        "risk_report": [
            {"category": "Latency", "description": "Execution delay risk", "mitigation": "Stress with slippage"}
        ],
    }


def test_render_summary_supports_markdown_and_json() -> None:
    payload = _sample_payload()

    markdown_text = render_markdown_summary(payload)
    json_text = render_summary(payload, "json")

    assert "# EPCM Run Summary" in markdown_text
    assert "order_flow_imbalance" in markdown_text
    assert '"run_config"' in json_text


def test_persist_run_artifacts_writes_expected_files(tmp_path: Path) -> None:
    payload = _sample_payload()
    prediction_frame = pd.DataFrame({"timestamp": ["2024-01-01T00:00:00Z"], "gmadl_prediction": [0.1]})
    equity_frame = pd.DataFrame({"timestamp": ["2024-01-01T00:00:00Z"], "equity": [10000.0]})
    shap_importance = pd.DataFrame({"feature": ["order_flow_imbalance"], "mean_abs_shap": [0.12]})
    shap_dependence = pd.DataFrame({"order_flow_imbalance": [0.1], "shap_value": [0.2]})

    saved_files = persist_run_artifacts(
        output_dir=tmp_path,
        output_prefix="demo",
        payload=payload,
        prediction_frame=prediction_frame,
        taker_equity=equity_frame,
        maker_equity=equity_frame,
        combined_equity=equity_frame,
        shap_importance=shap_importance,
        shap_dependence=shap_dependence,
    )

    assert len(saved_files) == 10
    for file_path in saved_files:
        assert file_path.exists()
    assert (tmp_path / "demo_summary.json").exists()
    assert (tmp_path / "demo_summary.md").exists()
    assert (tmp_path / "demo_predictions.csv").exists()
