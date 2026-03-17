"""SHAP-based explanation helpers for CatBoost models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from epcmbot.schemas import ShapSummary

try:
    import shap
except ImportError:  # pragma: no cover - exercised only when shap is unavailable.
    shap = None


def run_shap_analysis(model, feature_df: pd.DataFrame, feature_columns: list[str]) -> ShapSummary:
    """Compute SHAP importance and one dependence table for the top feature."""

    if shap is None:
        raise ImportError("shap is required for SHAP analysis. Install the 'shap' dependency first.")

    explainer = shap.TreeExplainer(model)
    feature_matrix = feature_df.loc[:, feature_columns]
    shap_values = explainer.shap_values(feature_matrix)
    shap_array = np.asarray(shap_values)
    mean_abs_shap = np.abs(shap_array).mean(axis=0)

    importance_frame = pd.DataFrame(
        {
            "feature": feature_columns,
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)

    top_feature = str(importance_frame.iloc[0]["feature"])
    top_feature_index = feature_columns.index(top_feature)
    dependence_frame = pd.DataFrame(
        {
            top_feature: feature_matrix[top_feature].to_numpy(),
            "shap_value": shap_array[:, top_feature_index],
        }
    )

    return ShapSummary(
        importance_frame=importance_frame,
        dependence_frame=dependence_frame,
        top_feature=top_feature,
    )
