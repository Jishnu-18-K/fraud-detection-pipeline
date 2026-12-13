"""End-to-end fraud detection pipeline orchestrator and CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from .config import CostConfig, PipelineConfig, PipelineValidationError
from .data import (
    REQUIRED_FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_synthetic_transactions,
    load_transactions_csv,
    validate_transactions_df,
)
from .evaluation import (
    CVExperimentResult,
    compute_threshold_metrics,
    cross_validate_strategy,
)
from .models import SUPPORTED_MODELS, SUPPORTED_STRATEGIES, build_training_pipeline
from .visualization import generate_all_plots


class FraudDetectionPipeline:
    """Orchestrates validation, CV across imbalance strategies, threshold tuning, and test evaluation."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        cost_config: Optional[CostConfig] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.cost_config = cost_config or CostConfig()
        self.config.validate()
        self.cost_config.validate()

        for model_name in self.config.models:
            if model_name not in SUPPORTED_MODELS:
                raise PipelineValidationError(
                    f"Unknown model {model_name!r}. Supported: {', '.join(SUPPORTED_MODELS)}."
                )
        for strategy_name in self.config.strategies:
            if strategy_name not in SUPPORTED_STRATEGIES:
                raise PipelineValidationError(
                    f"Unknown strategy {strategy_name!r}. Supported: {', '.join(SUPPORTED_STRATEGIES)}."
                )

    def run(
        self,
        df: Optional[pd.DataFrame] = None,
        input_csv: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Execute the full ML pipeline and persist reports/plots to ``config.output_dir``."""
        if df is not None and input_csv is not None:
            raise PipelineValidationError("Provide either 'df' or 'input_csv', not both.")

        used_synthetic = False
        if input_csv is not None:
            raw_df = load_transactions_csv(input_csv)
        elif df is not None:
            raw_df = validate_transactions_df(df, require_target=True)
        else:
            raw_df = generate_synthetic_transactions(
                n_samples=self.config.n_synthetic_samples,
                fraud_rate=self.config.fraud_rate,
                random_state=self.config.random_state,
            )
            raw_df = validate_transactions_df(raw_df, require_target=True)
            used_synthetic = True

        feature_cols = list(REQUIRED_FEATURE_COLUMNS)
        X = raw_df[feature_cols]
        y = raw_df[TARGET_COLUMN]
        amounts = raw_df["amount"].to_numpy(dtype=float)

        X_train, X_test, y_train, y_test, amt_train, amt_test = train_test_split(
            X,
            y,
            amounts,
            test_size=self.config.test_size,
            stratify=y,
            random_state=self.config.random_state,
        )

        train_minority = int((y_train == 1).sum())
        if train_minority < self.config.cv_folds:
            raise PipelineValidationError(
                f"Training split has only {train_minority} fraud samples, which is fewer than "
                f"cv_folds={self.config.cv_folds}. Increase dataset size or reduce --cv-folds."
            )

        cv_results: List[CVExperimentResult] = []
        for model_name in self.config.models:
            for strategy_name in self.config.strategies:
                result = cross_validate_strategy(
                    X=X_train,
                    y=y_train,
                    amounts=amt_train,
                    model_name=model_name,
                    strategy_name=strategy_name,
                    cv_folds=self.config.cv_folds,
                    cost_config=self.cost_config,
                    threshold_objective=self.config.threshold_objective,
                    random_state=self.config.random_state,
                )
                cv_results.append(result)

        cv_results_sorted = sorted(cv_results, key=lambda r: r.oof_pr_auc, reverse=True)
        best_cv = cv_results_sorted[0]

        best_pipeline = build_training_pipeline(
            model_name=best_cv.model_name,
            strategy_name=best_cv.strategy_name,
            minority_count=train_minority,
            random_state=self.config.random_state,
        )
        best_pipeline.fit(X_train, y_train)
        test_probs = best_pipeline.predict_proba(X_test)[:, 1]

        test_roc_auc = float(roc_auc_score(y_test, test_probs))
        test_pr_auc = float(average_precision_score(y_test, test_probs))
        test_default_metrics = compute_threshold_metrics(
            y_test.to_numpy(), test_probs, amt_test, 0.50, self.cost_config
        )
        test_tuned_metrics = compute_threshold_metrics(
            y_test.to_numpy(), test_probs, amt_test, best_cv.tuned_threshold, self.cost_config
        )

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if used_synthetic:
            raw_df.to_csv(output_dir / "synthetic_transactions.csv", index=False)

        comparison_df = pd.DataFrame([r.summary_row() for r in cv_results_sorted])
        comparison_csv_path = output_dir / "cv_comparison.csv"
        comparison_df.to_csv(comparison_csv_path, index=False)

        plot_paths: Dict[str, str] = {}
        if self.config.save_plots:
            plot_paths = generate_all_plots(
                y_train=y_train.to_numpy(),
                cv_results=cv_results_sorted,
                best_result=best_cv,
                y_test=y_test.to_numpy(),
                y_test_prob=test_probs,
                test_default_metrics=test_default_metrics,
                test_tuned_metrics=test_tuned_metrics,
                output_dir=output_dir,
            )

        summary: Dict[str, Any] = {
            "dataset": {
                "total_rows": int(len(raw_df)),
                "fraud_count": int(y.sum()),
                "fraud_rate": round(float(y.mean()), 5),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "source": "synthetic" if used_synthetic else str(input_csv or "dataframe"),
            },
            "best_model": {
                "model": best_cv.model_name,
                "strategy": best_cv.strategy_name,
                "cv_mean_roc_auc": round(best_cv.mean_roc_auc, 4),
                "cv_mean_pr_auc": round(best_cv.mean_pr_auc, 4),
                "oof_roc_auc": round(best_cv.oof_roc_auc, 4),
                "oof_pr_auc": round(best_cv.oof_pr_auc, 4),
                "tuned_threshold": round(best_cv.tuned_threshold, 4),
            },
            "test_evaluation": {
                "roc_auc": round(test_roc_auc, 4),
                "pr_auc": round(test_pr_auc, 4),
                "default_threshold": test_default_metrics.to_dict(),
                "tuned_threshold": test_tuned_metrics.to_dict(),
            },
            "cv_comparison": comparison_df.to_dict(orient="records"),
            "artifacts": {
                "cv_comparison_csv": str(comparison_csv_path),
                "plots": plot_paths,
            },
        }

        summary_json_path = output_dir / "metrics_summary.json"
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["artifacts"]["metrics_summary_json"] = str(summary_json_path)

        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for running the fraud detection pipeline."""
    parser = argparse.ArgumentParser(
        description="Imbalanced ML Fraud Detection Pipeline (SMOTE, CV, AUC-PR vs AUC-ROC, Threshold & Cost Tuning)"
    )
    parser.add_argument("--input", type=str, default=None, help="Optional path to input transactions CSV.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for reports and plots.")
    parser.add_argument("--samples", type=int, default=8000, help="Synthetic transactions to generate if --input is omitted.")
    parser.add_argument("--fraud-rate", type=float, default=0.018, help="Synthetic fraud rate in [0.002, 0.45].")
    parser.add_argument("--cv-folds", type=int, default=5, help="Number of Stratified K-Fold CV splits.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Fraction of data held out for testing.")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=list(SUPPORTED_STRATEGIES),
        choices=list(SUPPORTED_STRATEGIES),
        help="Imbalance handling strategies to benchmark.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(SUPPORTED_MODELS),
        choices=list(SUPPORTED_MODELS),
        help="Classifiers to benchmark.",
    )
    parser.add_argument(
        "--objective",
        type=str,
        default="cost",
        choices=["cost", "f1", "f2"],
        help="Threshold optimization objective.",
    )
    parser.add_argument("--fp-cost", type=float, default=12.0, help="Cost per false positive alert ($).")
    parser.add_argument("--fn-fixed-cost", type=float, default=25.0, help="Fixed admin cost per missed fraud ($).")
    parser.add_argument("--tp-review-cost", type=float, default=5.0, help="Review cost per caught fraud ($).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-plots", action="store_true", help="Disable saving matplotlib figures.")
    return parser


def format_console_report(summary: Dict[str, Any]) -> str:
    """Render a clean terminal summary of CV comparison and held-out test results."""
    ds = summary["dataset"]
    best = summary["best_model"]
    test_eval = summary["test_evaluation"]
    t_def = test_eval["default_threshold"]
    t_tun = test_eval["tuned_threshold"]

    lines = [
        "=" * 78,
        "FRAUD DETECTION ML PIPELINE SUMMARY",
        "=" * 78,
        f"Dataset: {ds['total_rows']} rows | Fraud: {ds['fraud_count']} ({ds['fraud_rate'] * 100:.2f}%) | "
        f"Train/Test: {ds['train_rows']}/{ds['test_rows']}",
        "",
        "Cross-Validation Comparison (sorted by OOF AUC-PR):",
    ]
    comp_df = pd.DataFrame(summary["cv_comparison"])
    cols = [
        "model",
        "strategy",
        "mean_cv_roc_auc",
        "mean_cv_pr_auc",
        "tuned_threshold",
        "tuned_f1",
        "tuned_recall",
        "tuned_net_savings",
    ]
    lines.append(comp_df[cols].to_string(index=False))
    lines.extend(
        [
            "",
            f"Selected Best Model: {best['model']} [{best['strategy']}] "
            f"(OOF AUC-PR={best['oof_pr_auc']:.4f}, OOF AUC-ROC={best['oof_roc_auc']:.4f})",
            "",
            f"Held-Out Test Evaluation | AUC-ROC: {test_eval['roc_auc']:.4f} | AUC-PR: {test_eval['pr_auc']:.4f}",
            f"  Default (0.50): Recall={t_def['recall']:.3f}, Precision={t_def['precision']:.3f}, "
            f"F1={t_def['f1']:.3f}, Total Cost=${t_def['total_cost']:,.2f}, Net Savings=${t_def['net_savings']:,.2f}",
            f"  Tuned   ({t_tun['threshold']:.2f}): Recall={t_tun['recall']:.3f}, Precision={t_tun['precision']:.3f}, "
            f"F1={t_tun['f1']:.3f}, Total Cost=${t_tun['total_cost']:,.2f}, "
            f"Net Savings=${t_tun['net_savings']:,.2f} ({t_tun['savings_pct']:.1f}% reduction)",
            f"  No-Model Baseline Fraud Cost: ${t_tun['baseline_no_model_cost']:,.2f}",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning exit code 0 on success or 1 on validation/runtime errors."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        config = PipelineConfig(
            output_dir=Path(args.output_dir),
            test_size=args.test_size,
            cv_folds=args.cv_folds,
            random_state=args.seed,
            n_synthetic_samples=args.samples,
            fraud_rate=args.fraud_rate,
            strategies=tuple(args.strategies),
            models=tuple(args.models),
            threshold_objective=args.objective,
            save_plots=not args.no_plots,
        )
        cost_config = CostConfig(
            false_positive_cost=args.fp_cost,
            missed_fraud_fixed_cost=args.fn_fixed_cost,
            investigation_cost_per_tp=args.tp_review_cost,
        )
        pipeline = FraudDetectionPipeline(config=config, cost_config=cost_config)
        summary = pipeline.run(input_csv=args.input)
        print(format_console_report(summary))
        print(f"Artifacts saved to: {Path(args.output_dir).resolve()}")
        return 0
    except PipelineValidationError as exc:
        print(f"[Validation Error] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[Unexpected Error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
