"""Matplotlib diagnostic plots for ROC vs PR, threshold tuning, cost curves, and strategy comparison."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fraud_pipeline_mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .evaluation import CVExperimentResult, ThresholdMetrics


def save_roc_vs_pr_plot(
    y_true: np.ndarray,
    results: List[CVExperimentResult],
    output_path: Path,
) -> Path:
    """Plot side-by-side ROC curves and Precision-Recall curves to contrast AUC-ROC vs AUC-PR."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    prevalence = float(np.mean(y_true))
    for res in results:
        label_base = f"{res.model_name} [{res.strategy_name}]"
        fpr, tpr, _ = roc_curve(y_true, res.oof_probs)
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{label_base} (ROC={res.oof_roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, res.oof_probs)
        axes[1].plot(rec, prec, lw=1.8, label=f"{label_base} (PR={res.oof_pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (0.500)")
    axes[0].set_title("ROC Curve (AUC-ROC)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].axhline(prevalence, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({prevalence:.3f})")
    axes[1].set_title("Precision-Recall Curve (AUC-PR)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Imbalanced Fraud Detection: AUC-ROC vs AUC-PR (Out-of-Fold CV)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_threshold_and_cost_plot(
    best_result: CVExperimentResult,
    output_path: Path,
) -> Path:
    """Plot threshold tuning curves: Precision/Recall/F1/F2 and Total Financial Cost."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    curve = best_result.threshold_curve

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    axes[0].plot(curve["threshold"], curve["precision"], label="Precision", lw=1.8)
    axes[0].plot(curve["threshold"], curve["recall"], label="Recall", lw=1.8)
    axes[0].plot(curve["threshold"], curve["f1"], label="F1", lw=1.8)
    axes[0].plot(curve["threshold"], curve["f2"], label="F2", lw=1.8, linestyle="-.")
    axes[0].axvline(0.50, color="gray", linestyle=":", label="Default (0.50)")
    axes[0].axvline(
        best_result.tuned_threshold,
        color="crimson",
        linestyle="--",
        label=f"Tuned ({best_result.tuned_threshold:.2f})",
    )
    axes[0].set_title("Classification Metrics vs Decision Threshold")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("Score")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(curve["threshold"], curve["total_cost"], color="navy", lw=2.0, label="Expected Total Cost")
    axes[1].axhline(
        best_result.default_threshold_metrics.baseline_no_model_cost,
        color="darkorange",
        linestyle="--",
        label="No-Model Baseline Cost",
    )
    axes[1].axvline(0.50, color="gray", linestyle=":", label="Default (0.50)")
    axes[1].axvline(
        best_result.tuned_threshold,
        color="crimson",
        linestyle="--",
        label=f"Min-Cost Threshold ({best_result.tuned_threshold:.2f})",
    )
    axes[1].set_title("Cost-Sensitive Threshold Optimization")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Total Cost ($)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle(
        f"Threshold Tuning & Cost Curve — {best_result.model_name} [{best_result.strategy_name}]",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_strategy_comparison_plot(
    results: List[CVExperimentResult],
    output_path: Path,
) -> Path:
    """Bar chart comparing CV AUC-PR, AUC-ROC, and Net Cost Savings across strategies."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{r.model_name}\n({r.strategy_name})" for r in results]
    x = np.arange(len(labels))
    width = 0.36

    fig, axes = plt.subplots(2, 1, figsize=(max(9, len(labels) * 1.15), 8.5))

    roc_vals = [r.mean_roc_auc for r in results]
    pr_vals = [r.mean_pr_auc for r in results]
    axes[0].bar(x - width / 2, roc_vals, width, label="Mean CV AUC-ROC", color="#4C72B0")
    axes[0].bar(x + width / 2, pr_vals, width, label="Mean CV AUC-PR", color="#DD8452")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Cross-Validation AUC-ROC vs AUC-PR by Model & Imbalance Strategy")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    savings_vals = [r.tuned_threshold_metrics.net_savings for r in results]
    colors = ["#2CA02C" if v >= 0 else "#D62728" for v in savings_vals]
    axes[1].bar(x, savings_vals, width=0.52, color=colors)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_ylabel("Net Savings vs No-Model ($)")
    axes[1].set_title("OOF Cost-Sensitive Net Savings at Tuned Threshold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_test_confusion_comparison_plot(
    y_test: np.ndarray,
    y_prob_test: np.ndarray,
    default_metrics: ThresholdMetrics,
    tuned_metrics: ThresholdMetrics,
    output_path: Path,
) -> Path:
    """Compare test-set confusion matrices at default (0.50) vs tuned threshold."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

    for ax, metrics, title_prefix in (
        (axes[0], default_metrics, "Default Threshold (0.50)"),
        (axes[1], tuned_metrics, f"Tuned Threshold ({tuned_metrics.threshold:.2f})"),
    ):
        y_pred = (y_prob_test >= metrics.threshold).astype(int)
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            display_labels=["Legit (0)", "Fraud (1)"],
            cmap="Blues",
            ax=ax,
            colorbar=False,
        )
        ax.set_title(
            f"{title_prefix}\nRecall={metrics.recall:.2f} | Precision={metrics.precision:.2f} | Cost=${metrics.total_cost:,.0f}"
        )

    fig.suptitle("Held-Out Test Confusion Matrix Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_all_plots(
    y_train: np.ndarray,
    cv_results: List[CVExperimentResult],
    best_result: CVExperimentResult,
    y_test: np.ndarray,
    y_test_prob: np.ndarray,
    test_default_metrics: ThresholdMetrics,
    test_tuned_metrics: ThresholdMetrics,
    output_dir: Path,
) -> Dict[str, str]:
    """Generate and save all diagnostic plots, returning a mapping of plot name to file path."""
    plots_dir = output_dir / "plots"
    # Limit ROC vs PR curves to top 6 strategies by OOF PR-AUC so the legend stays readable
    top_for_curves = sorted(cv_results, key=lambda r: r.oof_pr_auc, reverse=True)[:6]

    return {
        "roc_vs_pr": str(save_roc_vs_pr_plot(y_train, top_for_curves, plots_dir / "roc_vs_pr_curves.png")),
        "threshold_and_cost": str(
            save_threshold_and_cost_plot(best_result, plots_dir / "threshold_and_cost_tuning.png")
        ),
        "strategy_comparison": str(
            save_strategy_comparison_plot(cv_results, plots_dir / "strategy_comparison.png")
        ),
        "test_confusion_matrices": str(
            save_test_confusion_comparison_plot(
                y_test,
                y_test_prob,
                test_default_metrics,
                test_tuned_metrics,
                plots_dir / "test_confusion_matrices.png",
            )
        ),
    }
