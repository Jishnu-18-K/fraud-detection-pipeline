"""Model registry, imbalance samplers, and leak-free imblearn Pipeline builders."""

from __future__ import annotations

from typing import Any, Optional, Tuple

try:
    from imblearn.combine import SMOTETomek
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Missing dependency 'imbalanced-learn' (imported as 'imblearn'). "
        "Install all dependencies with 'pip install -r requirements.txt' or run 'run.bat' / 'run_pipeline.py'."
    ) from exc

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .config import PipelineValidationError
from .features import TransactionFeatureEngineer, build_column_transformer

SUPPORTED_STRATEGIES: Tuple[str, ...] = (
    "baseline",
    "smote",
    "undersample",
    "smote_tomek",
    "class_weight",
)

SUPPORTED_MODELS: Tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
)


def build_sampler(
    strategy_name: str,
    minority_count: Optional[int] = None,
    random_state: int = 42,
) -> Any:
    """Create an imbalanced-learn sampler for the requested strategy, or None."""
    if strategy_name not in SUPPORTED_STRATEGIES:
        raise PipelineValidationError(
            f"Unsupported imbalance strategy {strategy_name!r}. "
            f"Choose from: {', '.join(SUPPORTED_STRATEGIES)}."
        )

    if strategy_name in {"baseline", "class_weight"}:
        return None

    if strategy_name == "undersample":
        return RandomUnderSampler(random_state=random_state)

    if minority_count is not None and minority_count < 2:
        raise PipelineValidationError(
            f"SMOTE-based strategy '{strategy_name}' requires at least 2 minority samples in the training fold, "
            f"got {minority_count}."
        )

    # Clamp k_neighbors when minority class in a small dataset/fold has fewer than 6 samples
    k_neighbors = 5 if minority_count is None else max(1, min(5, minority_count - 1))

    if strategy_name == "smote":
        return SMOTE(k_neighbors=k_neighbors, random_state=random_state)

    return SMOTETomek(
        smote=SMOTE(k_neighbors=k_neighbors, random_state=random_state),
        random_state=random_state,
    )


def build_classifier(
    model_name: str,
    use_class_weight: bool = False,
    random_state: int = 42,
) -> Any:
    """Instantiate a supported scikit-learn classifier."""
    if model_name not in SUPPORTED_MODELS:
        raise PipelineValidationError(
            f"Unsupported model {model_name!r}. Choose from: {', '.join(SUPPORTED_MODELS)}."
        )

    class_weight = "balanced" if use_class_weight else None

    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=random_state,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=180,
            max_depth=12,
            min_samples_leaf=2,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=1,
        )
    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.06,
        max_depth=6,
        class_weight=class_weight,
        random_state=random_state,
    )


def build_training_pipeline(
    model_name: str,
    strategy_name: str,
    minority_count: Optional[int] = None,
    random_state: int = 42,
) -> ImbPipeline:
    """Assemble preprocessing, optional resampling, and classifier into one imblearn Pipeline."""
    sampler = build_sampler(
        strategy_name=strategy_name,
        minority_count=minority_count,
        random_state=random_state,
    )
    classifier = build_classifier(
        model_name=model_name,
        use_class_weight=(strategy_name == "class_weight"),
        random_state=random_state,
    )

    # Flatten feature engineering and encoding steps directly into ImbPipeline
    # because imblearn rejects nested Pipeline objects as intermediate steps.
    steps = [
        ("engineer", TransactionFeatureEngineer()),
        ("encode_scale", build_column_transformer()),
    ]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("classifier", classifier))
    return ImbPipeline(steps=steps)
