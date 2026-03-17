"""Schema and configuration models for the EPCM research pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_FEATURE_COLUMNS = [
    "relative_spread",
    "top_depth",
    "depth_imbalance",
    "net_volume",
    "order_flow_imbalance",
    "buy_vwap_deviation",
    "sell_vwap_deviation",
    "vwap_pressure",
]


@dataclass(slots=True)
class MarketSchemaConfig:
    """Describe the expected shape of a local market data table.

    Attributes:
        timestamp_column: Name of the timestamp column.
        symbol_column: Name of the symbol column.
        required_columns: Columns required by the research pipeline.
        enforce_monotonic_time: Whether timestamps must be strictly increasing.
        enforce_second_granularity: Whether sub-second timestamps should be rejected.
    """

    timestamp_column: str = "timestamp"
    symbol_column: str = "symbol"
    required_columns: tuple[str, ...] = (
        "timestamp",
        "symbol",
        "bid_price",
        "ask_price",
        "bid_size",
        "ask_size",
        "buy_volume",
        "sell_volume",
        "buy_vwap",
        "sell_vwap",
    )
    enforce_monotonic_time: bool = True
    enforce_second_granularity: bool = True


@dataclass(slots=True)
class TrainingConfig:
    """Configuration for model training and walk-forward validation."""

    feature_columns: list[str] = field(default_factory=lambda: list(DEFAULT_FEATURE_COLUMNS))
    target_column: str = "target_log_return"
    horizon_seconds: int = 3
    train_window_size: int = 120
    test_window_size: int = 30
    purge_window_size: int = 3
    n_outer_splits: int = 3
    n_inner_splits: int = 2
    optuna_trials: int = 5
    random_state: int = 42
    catboost_iterations: int = 80
    catboost_learning_rate: float = 0.05
    catboost_depth: int = 4
    catboost_l2_leaf_reg: float = 3.0
    gmadl_a: float = 25.0
    gmadl_b: float = 1.0


@dataclass(slots=True)
class BacktestConfig:
    """Configuration for taker and maker backtests."""

    threshold: float = 0.0
    notional: float = 1_000.0
    initial_cash: float = 10_000.0
    taker_fee_rate: float = 0.0004
    maker_fee_rate: float = 0.0001
    maker_max_order_wait_steps: int = 1
    periods_per_year: int = 31_536_000


@dataclass(slots=True)
class TrainingFoldResult:
    """Store per-fold validation outputs."""

    fold_id: int
    train_size: int
    test_size: int
    gmadl_score: float
    r2_score: float
    selected_params: dict[str, Any]


@dataclass(slots=True)
class TrainingArtifacts:
    """Store trained models, predictions, and fold diagnostics."""

    primary_model: Any
    baseline_model: Any
    prediction_frame: Any
    fold_results: list[TrainingFoldResult]
    feature_columns: list[str]


@dataclass(slots=True)
class ShapSummary:
    """Store SHAP summary tables used by NOTE and diagnostics."""

    importance_frame: Any
    dependence_frame: Any
    top_feature: str


@dataclass(slots=True)
class BacktestTrade:
    """Represent a simulated trade event."""

    timestamp: Any
    strategy: str
    action: str
    side: int
    price: float
    units: float
    fee: float


@dataclass(slots=True)
class BacktestResult:
    """Store the output of a backtest run."""

    strategy_name: str
    equity_curve: Any
    trades: list[BacktestTrade]
    signal_frame: Any


@dataclass(slots=True)
class MetricsReport:
    """Container for the key portfolio statistics."""

    annualized_compound_return: float
    annualized_standard_deviation: float
    sharpe_ratio: float
    information_ratio: float
    max_drawdown: float
    max_loss_duration_years: float
    adjusted_information_ratio: float
    t_statistic: float
    p_value: float

    def as_dict(self) -> dict[str, float]:
        """Return a plain dictionary for printing or serialization."""

        return asdict(self)


@dataclass(slots=True)
class RiskNote:
    """Describe a deployment or research risk."""

    category: str
    description: str
    mitigation: str
