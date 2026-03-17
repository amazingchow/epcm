"""Performance metrics for EPCM backtests."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from epcmbot.schemas import MetricsReport

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover - exercised only when scipy is unavailable.
    scipy_stats = None


def compute_gmadl_score(y_true, y_pred, a: float = 25.0, b: float = 1.0) -> float:
    """Compute the mean GMADL reward used to select the primary model."""

    y_true_array = np.asarray(y_true, dtype=float)
    y_pred_array = np.asarray(y_pred, dtype=float)
    reward = (1.0 / (1.0 + np.exp(-a * y_true_array * y_pred_array)) - 0.5) * np.abs(y_true_array) ** b
    return float(np.mean(reward))


def compute_r2_score(y_true, y_pred) -> float:
    """Compute the out-of-sample R-squared score."""

    y_true_array = np.asarray(y_true, dtype=float)
    y_pred_array = np.asarray(y_pred, dtype=float)
    centered = y_true_array - np.mean(y_true_array)
    denominator = np.sum(centered**2)
    if np.isclose(denominator, 0.0):
        return 0.0
    numerator = np.sum((y_true_array - y_pred_array) ** 2)
    return float(1.0 - numerator / denominator)


def compute_performance_metrics(
    equity_curve: pd.Series | pd.DataFrame, periods_per_year: int = 31_536_000
) -> MetricsReport:
    """Compute the core risk and return statistics used in the paper."""

    equity_series = _coerce_equity_series(equity_curve)
    returns = equity_series.pct_change().dropna()

    arc = annualized_compound_return(equity_series, periods_per_year)
    asd = annualized_standard_deviation(returns, periods_per_year)
    sharpe = arc / asd if not np.isclose(asd, 0.0) else 0.0
    mdd = max_drawdown(equity_series)
    mld = max_loss_duration_years(equity_series, periods_per_year)
    adjusted_ir = (arc**2 * math.copysign(1.0, arc)) / (asd * mdd) if asd > 0 and mdd > 0 else 0.0
    t_statistic, p_value = t_test_against_zero(returns)

    return MetricsReport(
        annualized_compound_return=arc,
        annualized_standard_deviation=asd,
        sharpe_ratio=sharpe,
        information_ratio=sharpe,
        max_drawdown=mdd,
        max_loss_duration_years=mld,
        adjusted_information_ratio=adjusted_ir,
        t_statistic=t_statistic,
        p_value=p_value,
    )


def annualized_compound_return(equity_curve: pd.Series, periods_per_year: int) -> float:
    """Compute annualized compound return from an equity curve."""

    if len(equity_curve) < 2:
        return 0.0
    starting_value = float(equity_curve.iloc[0])
    ending_value = float(equity_curve.iloc[-1])
    if starting_value <= 0 or ending_value <= 0:
        return 0.0
    years = max((len(equity_curve) - 1) / periods_per_year, 1 / periods_per_year)
    return float((ending_value / starting_value) ** (1 / years) - 1)


def annualized_standard_deviation(returns: pd.Series, periods_per_year: int) -> float:
    """Compute annualized volatility from simple returns."""

    if returns.empty:
        return 0.0
    return float(returns.std(ddof=1) * math.sqrt(periods_per_year))


def max_drawdown(equity_curve: pd.Series) -> float:
    """Compute maximum relative drawdown."""

    running_peak = equity_curve.cummax()
    drawdown = (running_peak - equity_curve) / running_peak.replace(0.0, np.nan)
    return float(drawdown.max(skipna=True) or 0.0)


def max_loss_duration_years(equity_curve: pd.Series, periods_per_year: int) -> float:
    """Compute the longest underwater period in years."""

    running_peak = equity_curve.cummax()
    underwater = equity_curve < running_peak
    longest = current = 0
    for value in underwater:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return float(longest / periods_per_year)


def t_test_against_zero(returns: pd.Series) -> tuple[float, float]:
    """Test whether mean returns differ from zero."""

    if returns.empty:
        return 0.0, 1.0
    sample = returns.to_numpy(dtype=float)
    if scipy_stats is not None:
        stat = scipy_stats.ttest_1samp(sample, popmean=0.0, nan_policy="omit")
        statistic = 0.0 if np.isnan(stat.statistic) else float(stat.statistic)
        p_value = 1.0 if np.isnan(stat.pvalue) else float(stat.pvalue)
        return statistic, p_value

    mean = float(np.mean(sample))
    std = float(np.std(sample, ddof=1))
    if np.isclose(std, 0.0):
        return 0.0, 1.0
    statistic = mean / (std / math.sqrt(len(sample)))
    p_value = 2 * (1 - NormalDist().cdf(abs(statistic)))
    return float(statistic), float(p_value)


def _coerce_equity_series(equity_curve: pd.Series | pd.DataFrame) -> pd.Series:
    """Normalize either a series or a DataFrame to a series."""

    if isinstance(equity_curve, pd.DataFrame):
        if "equity" not in equity_curve.columns:
            raise ValueError("Equity DataFrame must contain an 'equity' column.")
        return equity_curve["equity"]
    return equity_curve
