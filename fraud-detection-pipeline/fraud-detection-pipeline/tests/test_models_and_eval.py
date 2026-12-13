"""Tests for imbalanced pipelines, cross-validation, threshold tuning, and cost metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_pipeline.config import CostConfig, PipelineValidationError
from fraud_pipeline.data import REQUIRED_FEATURE_COLUMNS, generate_synthetic_transactions
from fraud_pipeline.evaluation import (
    compute_threshold_metrics,
    cross_validate_strategy,
    select_optimal_threshold,
    sweep_thresholds,
)
from fraud_pipeline.models import SUPPORTED_MODELS, SUPPORTED_STRATEGIES, build_training_pipeline


def test_compute_threshold_metrics_exact_cost_calculation() -> None:
    # 4 transactions: [TN, FP, FN, TP] at threshold 0.5
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])
    amounts = np.array([50.0, 40.0, 200.0, 300.0])
    cost_cfg = CostConfig(
        false_positive_cost=10.0,
        missed_fraud_fixed_cost=25.0,
        missed_fraud_amount_multiplier=1.0,
        investigation_cost_per_tp=5.0,
    )

    m = compute_threshold_metrics(y_true, y_prob, amounts, threshold=0.5, cost_config=cost_cfg)
    assert (m.tn, m.fp, m.fn, m.tp) == (1, 1, 1, 1)
    # FP=10 + FN=(25+200) + TP=5 = 240
    assert m.total_cost == pytest.approx(240.0)
    # Baseline (no model catches nothing): (25+200) + (25+300) = 550
    assert m.baseline_no_model_cost == pytest.approx(550.0)
    assert m.net_savings == pytest.approx(310.0)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)


def test_threshold_sweep_and_objectives() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.25, 0.60, 0.35, 0.85])
    amounts = np.array([20.0, 30.0, 40.0, 50.0, 500.0, 400.0])
    cost_cfg = CostConfig(false_positive_cost=10.0, missed_fraud_fixed_cost=20.0, investigation_cost_per_tp=5.0)

    sweep = sweep_thresholds(y_true, y_prob, amounts, cost_cfg)
    assert {"threshold", "precision", "recall", "f1", "f2", "total_cost"}.issubset(sweep.columns)

    t_cost = select_optimal_threshold(sweep, objective="cost")
    t_f1 = select_optimal_threshold(sweep, objective="f1")
    t_f2 = select_optimal_threshold(sweep, objective="f2")
    assert 0.02 <= t_cost <= 0.98
    assert 0.02 <= t_f1 <= 0.98
    assert 0.02 <= t_f2 <= 0.98
    # Because missed fraud is $520 vs $10 FP cost, cost-optimal threshold should catch the 0.35 fraud
    assert t_cost <= 0.35


@pytest.mark.parametrize("strategy", SUPPORTED_STRATEGIES)
def test_all_strategies_fit_and_predict_even_with_tiny_minority(strategy: str) -> None:
    df = generate_synthetic_transactions(n_samples=160, fraud_rate=0.03, random_state=17)
    # Keep only 3 fraud samples to test adaptive k_neighbors clamping in SMOTE / SMOTETomek
    legit = df[df["is_fraud"] == 0].iloc[:100]
    fraud = df[df["is_fraud"] == 1].iloc[:3]
    small_df = pd.concat([legit, fraud], ignore_index=True)

    X = small_df[list(REQUIRED_FEATURE_COLUMNS)]
    y = small_df["is_fraud"]
    pipe = build_training_pipeline(
        model_name="logistic_regression",
        strategy_name=strategy,
        minority_count=int((y == 1).sum()),
        random_state=42,
    )
    pipe.fit(X, y)
    probs = pipe.predict_proba(X)[:, 1]
    assert probs.shape == (len(small_df),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_cross_validate_strategy_produces_auc_roc_and_auc_pr(model_name: str) -> None:
    df = generate_synthetic_transactions(n_samples=400, fraud_rate=0.05, random_state=21)
    X = df[list(REQUIRED_FEATURE_COLUMNS)]
    y = df["is_fraud"]
    amounts = df["amount"].to_numpy(dtype=float)

    res = cross_validate_strategy(
        X=X,
        y=y,
        amounts=amounts,
        model_name=model_name,
        strategy_name="smote",
        cv_folds=3,
        cost_config=CostConfig(),
        threshold_objective="cost",
        random_state=42,
    )
    assert len(res.fold_roc_aucs) == 3
    assert len(res.fold_pr_aucs) == 3
    assert 0.5 < res.oof_roc_auc <= 1.0
    assert 0.05 < res.oof_pr_auc <= 1.0
    assert 0.02 <= res.tuned_threshold <= 0.98


def test_invalid_configs_and_too_many_cv_folds() -> None:
    with pytest.raises(PipelineValidationError, match="Unsupported model"):
        build_training_pipeline("xgboost_unknown", "baseline")

    with pytest.raises(PipelineValidationError, match="Unsupported imbalance strategy"):
        build_training_pipeline("logistic_regression", "unknown_sampler")

    with pytest.raises(PipelineValidationError, match="finite and >= 0"):
        CostConfig(false_positive_cost=-1.0).validate()

    df = generate_synthetic_transactions(n_samples=150, fraud_rate=0.02, random_state=2)
    with pytest.raises(PipelineValidationError, match="StratifiedKFold"):
        cross_validate_strategy(
            X=df[list(REQUIRED_FEATURE_COLUMNS)],
            y=df["is_fraud"],
            amounts=df["amount"].to_numpy(),
            model_name="logistic_regression",
            strategy_name="baseline",
            cv_folds=10,
            cost_config=CostConfig(),
        )
