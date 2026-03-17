import importlib.util

import pytest

from epcmbot.backtest import run_taker_backtest
from epcmbot.explain import run_shap_analysis
from epcmbot.metrics import compute_performance_metrics
from epcmbot.modeling import run_walk_forward_training
from epcmbot.schemas import BacktestConfig, TrainingConfig

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(module) is None for module in ["catboost", "optuna", "shap"]),
    reason="Optional modeling dependencies are not installed.",
)


def test_full_pipeline_runs_on_binance_fixture(feature_frame) -> None:
    training = run_walk_forward_training(
        feature_frame,
        TrainingConfig(
            train_window_size=180,
            test_window_size=40,
            purge_window_size=3,
            n_outer_splits=3,
            n_inner_splits=2,
            optuna_trials=1,
            catboost_iterations=40,
        ),
    )

    prediction_frame = training.prediction_frame.dropna(subset=["gmadl_prediction"])
    eval_frame = feature_frame.loc[prediction_frame.index].reset_index(drop=True)
    predictions = prediction_frame["gmadl_prediction"].reset_index(drop=True)

    taker_result = run_taker_backtest(eval_frame, predictions, BacktestConfig(threshold=0.0, notional=500.0))
    shap_summary = run_shap_analysis(training.primary_model, feature_frame, training.feature_columns)
    metrics = compute_performance_metrics(taker_result.equity_curve, periods_per_year=31_536_000)

    assert not prediction_frame.empty
    assert len(training.fold_results) == 3
    assert not shap_summary.importance_frame.empty
    assert shap_summary.top_feature in training.feature_columns
    assert metrics.max_drawdown >= 0
