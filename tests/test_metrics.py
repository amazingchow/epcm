import math

import pandas as pd

from epcmbot.metrics import compute_gmadl_score, compute_performance_metrics, max_drawdown


def test_compute_gmadl_score_rewards_correct_direction() -> None:
    good_score = compute_gmadl_score([0.02, -0.01], [0.01, -0.02], a=10.0, b=1.0)
    bad_score = compute_gmadl_score([0.02, -0.01], [-0.01, 0.02], a=10.0, b=1.0)

    assert good_score > bad_score


def test_compute_performance_metrics_returns_expected_drawdown() -> None:
    equity_curve = pd.Series([100.0, 120.0, 90.0, 95.0, 130.0])
    report = compute_performance_metrics(equity_curve, periods_per_year=252)

    assert math.isclose(max_drawdown(equity_curve), 0.25)
    assert math.isclose(report.max_drawdown, 0.25)
    assert report.annualized_standard_deviation > 0
