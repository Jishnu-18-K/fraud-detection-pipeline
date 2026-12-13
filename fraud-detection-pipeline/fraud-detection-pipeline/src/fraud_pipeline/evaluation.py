"""Cross-validation, AUC-ROC vs AUC-PR evaluation, threshold tuning, and cost-sensitive metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .config import CostConfig, PipelineValidationError
from .models import build_training_pipeline


@dataclass
class ThresholdMetrics:
    """Classification and financial cost metrics at a specific decision threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    f2: float
    tn: int
    fp: int
    fn: int
    tp: int
    total_cost: float
    baseline_no_model_cost: float
    net_savings: float
    savings_pct: float
    avg_cost_per_tx: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CVExperimentResult:
    """Results for one (model, imbalance_strategy) combination across Stratified K-Fold CV."""

    model_name: str
    strategy_name: str
    cv_folds: int
    fold_roc_aucs: List[float]
    fold_pr_aucs: List[float]
    mean_roc_auc: float
    std_roc_auc: float
    mean_pr_auc: float
    std_pr_auc: float
    oof_roc_auc: float
    oof_pr_auc: float
    tuned_threshold: float
    default_threshold_metrics: ThresholdMetrics
    tuned_threshold_metrics: ThresholdMetrics
    oof_probs: np.ndarray
    threshold_curve: pd.DataFrame

    def summary_row(self) -> Dict[str, Any]:
        """Return a flat summary dictionary suitable for comparison tables and JSON reports."""
        return {
            "model": self.model_name,
            "strategy": self.strategy_name,
            "mean_cv_roc_auc": round(self.mean_roc_auc, 4),
            "std_cv_roc_auc": round(self.std_roc_auc, 4),
            "mean_cv_pr_auc": round(self.mean_pr_auc, 4),
            "std_cv_pr_auc": round(self.std_pr_auc, 4),
            "oof_roc_auc": round(self.oof_roc_auc, 4),
            "oof_pr_auc": round(self.oof_pr_auc, 4),
            "tuned_threshold": round(self.tuned_threshold, 3),
            "default_f1": round(self.default_threshold_metrics.f1, 4),
            "tuned_f1": round(self.tuned_threshold_metrics.f1, 4),
            "default_recall": round(self.default_threshold_metrics.recall, 4),
            "tuned_recall": round(self.tuned_threshold_metrics.recall, 4),
            "default_cost": round(self.default_threshold_metrics.total_cost, 2),
            "tuned_cost": round(self.tuned_threshold_metrics.total_cost, 2),
            "tuned_net_savings": round(self.tuned_threshold_metrics.net_savings, 2),
            "tuned_savings_pct": round(self.tuned_threshold_metrics.savings_pct, 2),
        }


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    cost_config: CostConfig,
) -> ThresholdMetrics:
    """Compute confusion counts, classification metrics, and cost-sensitive savings at a threshold."""
    cost_config.validate()
    if not (0.0 <= threshold <= 1.0):
        raise PipelineValidationError(f"Decision threshold must be in [0.0, 1.0], got {threshold}.")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    amounts_arr = np.asarray(amounts, dtype=float)

    if not (len(y_true_arr) == len(y_prob_arr) == len(amounts_arr)):
        raise PipelineValidationError("y_true, y_prob, and amounts must have identical lengths.")
    if len(y_true_arr) == 0:
        raise PipelineValidationError("Cannot compute metrics on empty arrays.")

    y_pred = (y_prob_arr >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel())

    fn_mask = (y_true_arr == 1) & (y_pred == 0)
    fraud_mask = y_true_arr == 1

    fn_cost = float(
        np.sum(
            cost_config.missed_fraud_fixed_cost
            + cost_config.missed_fraud_amount_multiplier * amounts_arr[fn_mask]
        )
    )
    fp_cost = float(fp * cost_config.false_positive_cost)
    tp_cost = float(tp * cost_config.investigation_cost_per_tp)
    total_cost = fn_cost + fp_cost + tp_cost

    baseline_cost = float(
        np.sum(
            cost_config.missed_fraud_fixed_cost
            + cost_config.missed_fraud_amount_multiplier * amounts_arr[fraud_mask]
        )
    )
    net_savings = baseline_cost - total_cost
    savings_pct = (net_savings / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

    return ThresholdMetrics(
        threshold=float(threshold),
        precision=float(precision_score(y_true_arr, y_pred, zero_division=0)),
        recall=float(recall_score(y_true_arr, y_pred, zero_division=0)),
        f1=float(f1_score(y_true_arr, y_pred, zero_division=0)),
        f2=float(fbeta_score(y_true_arr, y_pred, beta=2.0, zero_division=0)),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        total_cost=total_cost,
        baseline_no_model_cost=baseline_cost,
        net_savings=net_savings,
        savings_pct=savings_pct,
        avg_cost_per_tx=total_cost / len(y_true_arr),
    )


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    cost_config: CostConfig,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, F2, and financial cost across candidate thresholds."""
    grid = np.linspace(0.02, 0.98, 97) if thresholds is None else np.asarray(thresholds, dtype=float)
    if len(grid) == 0:
        raise PipelineValidationError("Threshold grid cannot be empty.")

    rows = [
        compute_threshold_metrics(y_true, y_prob, amounts, float(t), cost_config).to_dict()
        for t in grid
    ]
    return pd.DataFrame(rows)


def select_optimal_threshold(sweep_df: pd.DataFrame, objective: str = "cost") -> float:
    """Select the best threshold from a threshold sweep table."""
    if sweep_df.empty:
        raise PipelineValidationError("Cannot select optimal threshold from an empty sweep DataFrame.")

    if objective == "cost":
        best_idx = sweep_df.sort_values(
            by=["total_cost", "f2", "threshold"],
            ascending=[True, False, True],
        ).index[0]
    elif objective == "f1":
        best_idx = sweep_df.sort_values(
            by=["f1", "total_cost", "threshold"],
            ascending=[False, True, True],
        ).index[0]
    elif objective == "f2":
        best_idx = sweep_df.sort_values(
            by=["f2", "total_cost", "threshold"],
            ascending=[False, True, True],
        ).index[0]
    else:
        raise PipelineValidationError(f"Unsupported threshold objective {objective!r}.")

    return float(sweep_df.loc[best_idx, "threshold"])


def cross_validate_strategy(
    X: pd.DataFrame,
    y: pd.Series,
    amounts: np.ndarray,
    model_name: str,
    strategy_name: str,
    cv_folds: int,
    cost_config: CostConfig,
    threshold_objective: str = "cost",
    random_state: int = 42,
) -> CVExperimentResult:
    """Run Stratified K-Fold CV with in-fold resampling and OOF threshold tuning."""
    y_arr = np.asarray(y, dtype=int)
    amounts_arr = np.asarray(amounts, dtype=float)

    minority_count = int((y_arr == 1).sum())
    majority_count = int((y_arr == 0).sum())
    if cv_folds < 2:
        raise PipelineValidationError(f"cv_folds must be >= 2, got {cv_folds}.")
    if minority_count < cv_folds or majority_count < cv_folds:
        raise PipelineValidationError(
            f"Cannot run {cv_folds}-fold StratifiedKFold with class counts "
            f"{{0: {majority_count}, 1: {minority_count}}}."
        )

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(y_arr), dtype=float)
    fold_roc_aucs: List[float] = []
    fold_pr_aucs: List[float] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y_arr)):
        X_train_fold = X.iloc[train_idx]
        y_train_fold = y_arr[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y_arr[val_idx]

        fold_minority = int((y_train_fold == 1).sum())
        pipe = build_training_pipeline(
            model_name=model_name,
            strategy_name=strategy_name,
            minority_count=fold_minority,
            random_state=random_state + fold_idx,
        )
        pipe.fit(X_train_fold, y_train_fold)

        val_probs = pipe.predict_proba(X_val_fold)[:, 1]
        oof_probs[val_idx] = val_probs
        fold_roc_aucs.append(float(roc_auc_score(y_val_fold, val_probs)))
        fold_pr_aucs.append(float(average_precision_score(y_val_fold, val_probs)))

    oof_roc_auc = float(roc_auc_score(y_arr, oof_probs))
    oof_pr_auc = float(average_precision_score(y_arr, oof_probs))

    threshold_curve = sweep_thresholds(y_arr, oof_probs, amounts_arr, cost_config)
    tuned_threshold = select_optimal_threshold(threshold_curve, objective=threshold_objective)

    default_metrics = compute_threshold_metrics(y_arr, oof_probs, amounts_arr, 0.50, cost_config)
    tuned_metrics = compute_threshold_metrics(y_arr, oof_probs, amounts_arr, tuned_threshold, cost_config)

    return CVExperimentResult(
        model_name=model_name,
        strategy_name=strategy_name,
        cv_folds=cv_folds,
        fold_roc_aucs=fold_roc_aucs,
        fold_pr_aucs=fold_pr_aucs,
        mean_roc_auc=float(np.mean(fold_roc_aucs)),
        std_roc_auc=float(np.std(fold_roc_aucs)),
        mean_pr_auc=float(np.mean(fold_pr_aucs)),
        std_pr_auc=float(np.std(fold_pr_aucs)),
        oof_roc_auc=oof_roc_auc,
        oof_pr_auc=oof_pr_auc,
        tuned_threshold=tuned_threshold,
        default_threshold_metrics=default_metrics,
        tuned_threshold_metrics=tuned_metrics,
        oof_probs=oof_probs,
        threshold_curve=threshold_curve,
    )
