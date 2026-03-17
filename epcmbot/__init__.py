"""EPCM bot package."""

from epcmbot.backtest import CombinedBacktester, MakerBacktester, TakerBacktester
from epcmbot.data import load_market_frame
from epcmbot.explain import run_shap_analysis
from epcmbot.features import build_feature_frame
from epcmbot.metrics import compute_performance_metrics
from epcmbot.modeling import run_walk_forward_training

__all__ = [
    "CombinedBacktester",
    "MakerBacktester",
    "TakerBacktester",
    "build_feature_frame",
    "compute_performance_metrics",
    "load_market_frame",
    "run_shap_analysis",
    "run_walk_forward_training",
]
