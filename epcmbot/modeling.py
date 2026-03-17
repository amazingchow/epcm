"""Model training for the EPCM CatBoost research pipeline."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from epcmbot.metrics import compute_gmadl_score, compute_r2_score
from epcmbot.schemas import TrainingArtifacts, TrainingConfig, TrainingFoldResult
from epcmbot.validation import RollingTimeSeriesSplitter

try:
    import optuna
except ImportError:  # pragma: no cover - exercised only when optuna is unavailable.
    optuna = None

try:
    from catboost import CatBoostRegressor
except ImportError:  # pragma: no cover - exercised only when catboost is unavailable.
    CatBoostRegressor = None


def run_walk_forward_training(feature_df: pd.DataFrame, config: TrainingConfig) -> TrainingArtifacts:
    """Train the primary and baseline models with walk-forward validation."""

    _require_training_dependencies()

    outer_splitter = RollingTimeSeriesSplitter(
        train_window_size=config.train_window_size,
        test_window_size=config.test_window_size,
        purge_window_size=config.purge_window_size,
        n_splits=config.n_outer_splits,
    )

    prediction_frame = feature_df[["timestamp", "symbol", config.target_column, "bid_price", "ask_price"]].copy()
    prediction_frame["gmadl_prediction"] = np.nan
    prediction_frame["baseline_prediction"] = np.nan

    fold_results: list[TrainingFoldResult] = []
    selected_param_sets: list[dict[str, float]] = []
    baseline_param_sets: list[dict[str, float]] = []

    for fold_id, (train_idx, test_idx) in enumerate(outer_splitter.split(len(feature_df)), start=1):
        train_frame = feature_df.iloc[train_idx].reset_index(drop=True)
        test_frame = feature_df.iloc[test_idx].reset_index(drop=True)

        gmadl_params = _optimize_params(train_frame, config, scoring="gmadl")
        baseline_params = _optimize_params(train_frame, config, scoring="r2")

        gmadl_model = _fit_model(train_frame, config, gmadl_params)
        baseline_model = _fit_model(train_frame, config, baseline_params)

        test_features = test_frame.loc[:, config.feature_columns]
        y_test = test_frame[config.target_column].to_numpy()
        gmadl_predictions = gmadl_model.predict(test_features)
        baseline_predictions = baseline_model.predict(test_features)

        prediction_frame.loc[test_idx, "gmadl_prediction"] = gmadl_predictions
        prediction_frame.loc[test_idx, "baseline_prediction"] = baseline_predictions

        fold_results.append(
            TrainingFoldResult(
                fold_id=fold_id,
                train_size=len(train_idx),
                test_size=len(test_idx),
                gmadl_score=compute_gmadl_score(y_test, gmadl_predictions, a=config.gmadl_a, b=config.gmadl_b),
                r2_score=compute_r2_score(y_test, baseline_predictions),
                selected_params=gmadl_params,
            )
        )
        selected_param_sets.append(gmadl_params)
        baseline_param_sets.append(baseline_params)

    final_primary_model = _fit_model(feature_df, config, _aggregate_params(selected_param_sets))
    final_baseline_model = _fit_model(feature_df, config, _aggregate_params(baseline_param_sets))

    return TrainingArtifacts(
        primary_model=final_primary_model,
        baseline_model=final_baseline_model,
        prediction_frame=prediction_frame,
        fold_results=fold_results,
        feature_columns=list(config.feature_columns),
    )


def _optimize_params(train_frame: pd.DataFrame, config: TrainingConfig, scoring: str) -> dict[str, float]:
    """Search CatBoost hyperparameters with Optuna."""

    if optuna is None:
        return _default_params(config)
    if len(train_frame) < config.test_window_size * 2 + config.purge_window_size + 5:
        return _default_params(config)

    max_inner_splits = RollingTimeSeriesSplitter(
        train_window_size=min(
            config.train_window_size, max(len(train_frame) - config.test_window_size - config.purge_window_size, 10)
        ),
        test_window_size=max(5, min(config.test_window_size, max(len(train_frame) // 4, 5))),
        purge_window_size=min(config.purge_window_size, 5),
        n_splits=max(1, min(config.n_inner_splits, 2)),
    )

    def objective(trial: optuna.trial.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", 3, 6),
            "iterations": trial.suggest_int("iterations", 40, max(config.catboost_iterations, 60)),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 8.0),
        }
        split_scores = []
        try:
            inner_splits = list(max_inner_splits.split(len(train_frame)))
        except ValueError:
            return float("-inf")
        for inner_train_idx, inner_test_idx in inner_splits:
            inner_train = train_frame.iloc[inner_train_idx]
            inner_test = train_frame.iloc[inner_test_idx]
            model = _fit_model(inner_train, config, params)
            predictions = model.predict(inner_test.loc[:, config.feature_columns])
            targets = inner_test[config.target_column].to_numpy()
            if scoring == "gmadl":
                split_scores.append(compute_gmadl_score(targets, predictions, a=config.gmadl_a, b=config.gmadl_b))
            else:
                split_scores.append(compute_r2_score(targets, predictions))
        return float(np.mean(split_scores))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=config.optuna_trials, show_progress_bar=False)
    best_params = dict(study.best_trial.params)
    return best_params


def _fit_model(frame: pd.DataFrame, config: TrainingConfig, params: dict[str, float]):
    """Fit one CatBoost regressor."""

    if CatBoostRegressor is None:
        raise ImportError("catboost is required for model training. Install the 'catboost' dependency first.")

    model = CatBoostRegressor(
        loss_function="RMSE",
        random_seed=config.random_state,
        verbose=False,
        allow_writing_files=False,
        depth=int(params.get("depth", config.catboost_depth)),
        iterations=int(params.get("iterations", config.catboost_iterations)),
        learning_rate=float(params.get("learning_rate", config.catboost_learning_rate)),
        l2_leaf_reg=float(params.get("l2_leaf_reg", config.catboost_l2_leaf_reg)),
    )
    model.fit(frame.loc[:, config.feature_columns], frame[config.target_column])
    return model


def _default_params(config: TrainingConfig) -> dict[str, float]:
    """Return a deterministic fallback parameter set."""

    return {
        "depth": config.catboost_depth,
        "iterations": config.catboost_iterations,
        "learning_rate": config.catboost_learning_rate,
        "l2_leaf_reg": config.catboost_l2_leaf_reg,
    }


def _aggregate_params(param_sets: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate multiple parameter sets into one final configuration."""

    if not param_sets:
        return {}

    aggregated: dict[str, float] = {}
    numeric_keys = sorted(param_sets[0].keys())
    for key in numeric_keys:
        values = [params[key] for params in param_sets if key in params]
        if not values:
            continue
        if all(float(value).is_integer() for value in values):
            aggregated[key] = int(round(sum(values) / len(values)))
        else:
            aggregated[key] = float(sum(values) / len(values))

    exact_counts = Counter(tuple(sorted(params.items())) for params in param_sets)
    if exact_counts:
        best_exact = dict(exact_counts.most_common(1)[0][0])
        aggregated.update(best_exact)
    return aggregated


def _require_training_dependencies() -> None:
    """Raise a clear error when optional model dependencies are absent."""

    missing = []
    if CatBoostRegressor is None:
        missing.append("catboost")
    if optuna is None:
        missing.append("optuna")
    if missing:
        joined = ", ".join(missing)
        raise ImportError(f"Missing training dependencies: {joined}")
