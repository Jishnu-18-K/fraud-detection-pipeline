"""Configuration dataclasses and validation for the fraud detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


class PipelineValidationError(ValueError):
    """Raised when input data or pipeline configuration fails validation."""


@dataclass(frozen=True)
class CostConfig:
    """Financial cost model used for cost-sensitive evaluation and threshold tuning.

    Attributes:
        false_positive_cost: Operational & customer-friction cost of flagging a legitimate transaction.
        missed_fraud_fixed_cost: Fixed administrative cost when a fraudulent transaction is missed.
        missed_fraud_amount_multiplier: Fraction of transaction amount lost on a missed fraud (e.g., 1.0 = 100%).
        investigation_cost_per_tp: Operational cost to review/block a correctly flagged fraudulent transaction.
    """

    false_positive_cost: float = 12.0
    missed_fraud_fixed_cost: float = 25.0
    missed_fraud_amount_multiplier: float = 1.0
    investigation_cost_per_tp: float = 5.0

    def validate(self) -> None:
        """Validate that all configured costs are finite and non-negative."""
        fields = (
            ("false_positive_cost", self.false_positive_cost),
            ("missed_fraud_fixed_cost", self.missed_fraud_fixed_cost),
            ("missed_fraud_amount_multiplier", self.missed_fraud_amount_multiplier),
            ("investigation_cost_per_tp", self.investigation_cost_per_tp),
        )
        for name, value in fields:
            if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PipelineValidationError(f"{name} must be a numeric value, got {value!r}.")
            if value < 0 or value != value or value in (float("inf"), float("-inf")):
                raise PipelineValidationError(f"{name} must be finite and >= 0, got {value!r}.")


@dataclass(frozen=True)
class PipelineConfig:
    """End-to-end execution configuration for training, CV, tuning, and reporting."""

    output_dir: Path = Path("outputs")
    test_size: float = 0.25
    cv_folds: int = 5
    random_state: int = 42
    n_synthetic_samples: int = 8000
    fraud_rate: float = 0.018
    strategies: Tuple[str, ...] = ("baseline", "smote", "undersample", "smote_tomek", "class_weight")
    models: Tuple[str, ...] = ("logistic_regression", "random_forest", "hist_gradient_boosting")
    threshold_objective: str = "cost"
    save_plots: bool = True

    def validate(self) -> None:
        """Validate pipeline hyperparameters and choices."""
        if not (0.05 <= self.test_size <= 0.5):
            raise PipelineValidationError(
                f"test_size must be between 0.05 and 0.5, got {self.test_size}."
            )
        if not isinstance(self.cv_folds, int) or isinstance(self.cv_folds, bool) or self.cv_folds < 2:
            raise PipelineValidationError(f"cv_folds must be an integer >= 2, got {self.cv_folds!r}.")
        if not isinstance(self.n_synthetic_samples, int) or self.n_synthetic_samples < 100:
            raise PipelineValidationError(
                f"n_synthetic_samples must be an integer >= 100, got {self.n_synthetic_samples!r}."
            )
        if not (0.002 <= self.fraud_rate <= 0.45):
            raise PipelineValidationError(
                f"fraud_rate must be between 0.002 and 0.45, got {self.fraud_rate}."
            )
        if not self.strategies:
            raise PipelineValidationError("At least one imbalance strategy must be specified.")
        if not self.models:
            raise PipelineValidationError("At least one model must be specified.")
        if self.threshold_objective not in {"cost", "f1", "f2"}:
            raise PipelineValidationError(
                f"threshold_objective must be 'cost', 'f1', or 'f2', got {self.threshold_objective!r}."
            )
