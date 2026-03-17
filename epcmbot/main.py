"""CLI entrypoint for the EPCM research pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from epcmbot.backtest import CombinedBacktester, run_maker_backtest, run_taker_backtest
from epcmbot.data import load_market_frame
from epcmbot.explain import run_shap_analysis
from epcmbot.features import build_feature_frame
from epcmbot.metrics import compute_performance_metrics
from epcmbot.modeling import run_walk_forward_training
from epcmbot.risk import generate_risk_report
from epcmbot.schemas import BacktestConfig, TrainingConfig


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(description="Run the EPCM crypto microstructure pipeline.")
    parser.add_argument("--input", required=True, help="Local CSV or Parquet market data file.")
    parser.add_argument("--threshold", type=float, default=0.0, help="Signal threshold for backtests.")
    parser.add_argument("--train-window", type=int, default=120, help="Training window size.")
    parser.add_argument("--test-window", type=int, default=30, help="Test window size.")
    parser.add_argument("--purge-window", type=int, default=3, help="Purge window size.")
    parser.add_argument("--optuna-trials", type=int, default=5, help="Number of Optuna trials.")
    parser.add_argument(
        "--stdout-format",
        choices=["markdown", "json"],
        default="markdown",
        help="Format used for terminal output.",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional directory for saving run artifacts (summary, metrics, predictions, SHAP, equities).",
    )
    parser.add_argument("--output-prefix", default="epcm_run", help="Filename prefix used for saved artifacts.")
    return parser


def build_summary_payload(
    *,
    args: argparse.Namespace,
    market_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    valid_predictions: pd.DataFrame,
    training,
    shap_summary,
    taker_metrics: dict[str, float],
    maker_metrics: dict[str, float],
    combined_metrics: dict[str, float],
) -> dict[str, Any]:
    """Build a structured payload used by stdout rendering and artifact persistence."""

    return {
        "run_config": {
            "input": args.input,
            "threshold": args.threshold,
            "train_window": args.train_window,
            "test_window": args.test_window,
            "purge_window": args.purge_window,
            "optuna_trials": args.optuna_trials,
        },
        "dataset": {
            "raw_rows": len(market_df),
            "feature_rows": len(feature_df),
            "prediction_rows": len(valid_predictions),
            "symbols": sorted(market_df["symbol"].dropna().unique().tolist()),
        },
        "metrics": {
            "taker": taker_metrics,
            "maker": maker_metrics,
            "combined": combined_metrics,
        },
        "fold_results": [asdict(fold) for fold in training.fold_results],
        "shap": {
            "top_feature": shap_summary.top_feature,
            "top_importance": shap_summary.importance_frame.head(10).to_dict(orient="records"),
        },
        "risk_report": [asdict(risk) for risk in generate_risk_report()],
    }


def render_summary(payload: dict[str, Any], output_format: str) -> str:
    """Render summary payload to either JSON or Markdown."""

    if output_format == "json":
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    if output_format == "markdown":
        return render_markdown_summary(payload)
    raise ValueError(f"Unsupported output format: {output_format}")


def render_markdown_summary(payload: dict[str, Any]) -> str:
    """Render a readable Markdown report for terminal output."""

    lines = [
        "-" * 100,
        "",
        "# EPCM Run Summary",
        "",
        "## Dataset",
        f"- Input: `{payload['run_config']['input']}`",
        f"- Raw rows: `{payload['dataset']['raw_rows']}`",
        f"- Feature rows: `{payload['dataset']['feature_rows']}`",
        f"- Prediction rows: `{payload['dataset']['prediction_rows']}`",
        f"- Symbols: `{', '.join(payload['dataset']['symbols'])}`",
        "",
        "## Metrics",
        "| Strategy | ARC | ASD | Sharpe | MDD | MLD(years) | p-value |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for strategy in ["taker", "maker", "combined"]:
        report = payload["metrics"][strategy]
        lines.append(
            "| "
            + strategy
            + " | "
            + f"{report['annualized_compound_return']:.6f} | "
            + f"{report['annualized_standard_deviation']:.6f} | "
            + f"{report['sharpe_ratio']:.6f} | "
            + f"{report['max_drawdown']:.6f} | "
            + f"{report['max_loss_duration_years']:.6f} | "
            + f"{report['p_value']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## SHAP",
            f"- Top feature: `{payload['shap']['top_feature']}`",
            "",
            "## Risk Notes",
        ]
    )
    for note in payload["risk_report"]:
        lines.append(f"- `{note['category']}`: {note['description']} 缓释建议: {note['mitigation']}")

    if payload.get("saved_files"):
        lines.extend(["", "## Saved Files"])
        for file_path in payload["saved_files"]:
            lines.append(f"- `{file_path}`")

    lines.extend(["", "-" * 100])

    return "\n".join(lines)


def persist_run_artifacts(
    *,
    output_dir: str | Path,
    output_prefix: str,
    payload: dict[str, Any],
    prediction_frame: pd.DataFrame,
    taker_equity: pd.DataFrame,
    maker_equity: pd.DataFrame,
    combined_equity: pd.DataFrame,
    shap_importance: pd.DataFrame,
    shap_dependence: pd.DataFrame,
) -> list[Path]:
    """Persist run artifacts under the requested output directory."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    summary_json_path = output_path / f"{output_prefix}_summary.json"
    summary_md_path = output_path / f"{output_prefix}_summary.md"
    folds_path = output_path / f"{output_prefix}_fold_results.csv"
    prediction_path = output_path / f"{output_prefix}_predictions.csv"
    taker_path = output_path / f"{output_prefix}_taker_equity.csv"
    maker_path = output_path / f"{output_prefix}_maker_equity.csv"
    combined_path = output_path / f"{output_prefix}_combined_equity.csv"
    shap_importance_path = output_path / f"{output_prefix}_shap_importance.csv"
    shap_dependence_path = output_path / f"{output_prefix}_shap_dependence.csv"
    risk_path = output_path / f"{output_prefix}_risk_report.json"

    summary_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    summary_md_path.write_text(render_markdown_summary(payload), encoding="utf-8")
    pd.DataFrame(payload["fold_results"]).to_csv(folds_path, index=False)
    prediction_frame.to_csv(prediction_path, index=False)
    taker_equity.to_csv(taker_path, index=False)
    maker_equity.to_csv(maker_path, index=False)
    combined_equity.to_csv(combined_path, index=False)
    shap_importance.to_csv(shap_importance_path, index=False)
    shap_dependence.to_csv(shap_dependence_path, index=False)
    risk_path.write_text(json.dumps(payload["risk_report"], ensure_ascii=False, indent=2), encoding="utf-8")

    return [
        summary_json_path,
        summary_md_path,
        folds_path,
        prediction_path,
        taker_path,
        maker_path,
        combined_path,
        shap_importance_path,
        shap_dependence_path,
        risk_path,
    ]


def main() -> None:
    """Run the full EPCM workflow from a local market table."""

    parser = build_parser()
    args = parser.parse_args()

    market_df = load_market_frame(args.input)
    feature_df = build_feature_frame(market_df)
    training_config = TrainingConfig(
        train_window_size=args.train_window,
        test_window_size=args.test_window,
        purge_window_size=args.purge_window,
        optuna_trials=args.optuna_trials,
    )
    training = run_walk_forward_training(feature_df, training_config)

    valid_mask = training.prediction_frame["gmadl_prediction"].notna()
    valid_predictions = training.prediction_frame.loc[valid_mask].reset_index(drop=True)
    feature_eval = feature_df.loc[valid_mask].reset_index(drop=True)
    backtest_config = BacktestConfig(threshold=args.threshold)

    taker_result = run_taker_backtest(feature_eval, valid_predictions["gmadl_prediction"], backtest_config)
    maker_result = run_maker_backtest(feature_eval, valid_predictions["gmadl_prediction"], backtest_config)
    combined_result = CombinedBacktester().run(taker_result, maker_result)

    shap_summary = run_shap_analysis(training.primary_model, feature_df, training.feature_columns)
    taker_metrics = compute_performance_metrics(taker_result.equity_curve, backtest_config.periods_per_year).as_dict()
    maker_metrics = compute_performance_metrics(maker_result.equity_curve, backtest_config.periods_per_year).as_dict()
    combined_metrics = compute_performance_metrics(
        combined_result.equity_curve, backtest_config.periods_per_year
    ).as_dict()

    payload = build_summary_payload(
        args=args,
        market_df=market_df,
        feature_df=feature_df,
        valid_predictions=valid_predictions,
        training=training,
        shap_summary=shap_summary,
        taker_metrics=taker_metrics,
        maker_metrics=maker_metrics,
        combined_metrics=combined_metrics,
    )

    if args.output_dir:
        saved_files = persist_run_artifacts(
            output_dir=args.output_dir,
            output_prefix=args.output_prefix,
            payload=payload,
            prediction_frame=training.prediction_frame,
            taker_equity=taker_result.equity_curve,
            maker_equity=maker_result.equity_curve,
            combined_equity=combined_result.equity_curve,
            shap_importance=shap_summary.importance_frame,
            shap_dependence=shap_summary.dependence_frame,
        )
        payload["saved_files"] = [str(path) for path in saved_files]

    print(render_summary(payload, args.stdout_format))


if __name__ == "__main__":
    main()
