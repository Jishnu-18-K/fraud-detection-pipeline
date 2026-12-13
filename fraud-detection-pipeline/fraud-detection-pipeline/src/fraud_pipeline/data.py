"""Dataset generation, CSV loading, and strict input validation."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .config import PipelineValidationError

REQUIRED_FEATURE_COLUMNS: Tuple[str, ...] = (
    "account_id",
    "timestamp_hours",
    "amount",
    "merchant_category",
    "channel",
    "distance_from_home_km",
    "is_international",
    "device_age_days",
)
TARGET_COLUMN = "is_fraud"
ALLOWED_CHANNELS = ("pos", "online", "mobile", "atm")
ALLOWED_CATEGORIES = ("grocery", "electronics", "travel", "dining", "retail", "digital_goods")


def generate_synthetic_transactions(
    n_samples: int = 8000,
    fraud_rate: float = 0.018,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic imbalanced transaction dataset with overlapping fraud signals.

    Args:
        n_samples: Total number of transactions to simulate (must be >= 100).
        fraud_rate: Approximate target fraction of fraudulent transactions in (0.002, 0.45).
        random_state: Seed for reproducible simulation.

    Returns:
        DataFrame sorted by ``timestamp_hours`` containing transaction features and ``is_fraud``.
    """
    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 100:
        raise PipelineValidationError(f"n_samples must be an integer >= 100, got {n_samples!r}.")
    if not (0.002 <= fraud_rate <= 0.45):
        raise PipelineValidationError(f"fraud_rate must be between 0.002 and 0.45, got {fraud_rate!r}.")

    rng = np.random.default_rng(random_state)
    n_accounts = max(50, n_samples // 15)
    account_ids = rng.integers(1000, 1000 + n_accounts, size=n_samples)

    # Per-account baseline spend profile (log-normal)
    account_base_log_mean = rng.normal(loc=3.6, scale=0.65, size=n_accounts)
    acc_idx = account_ids - 1000

    # Timestamps spanning 30 days (0..720 hours) with daytime activity bias
    days = rng.integers(0, 30, size=n_samples)
    daytime_hours = np.clip(rng.normal(loc=14.5, scale=4.5, size=n_samples), 0.0, 23.99)
    timestamp_hours = np.round(days * 24.0 + daytime_hours, 3)

    merchant_category = rng.choice(ALLOWED_CATEGORIES, size=n_samples, p=[0.28, 0.14, 0.10, 0.22, 0.16, 0.10])
    channel = rng.choice(ALLOWED_CHANNELS, size=n_samples, p=[0.42, 0.30, 0.20, 0.08])

    category_amount_shift = np.select(
        [
            merchant_category == "electronics",
            merchant_category == "travel",
            merchant_category == "grocery",
            merchant_category == "dining",
        ],
        [0.85, 1.15, -0.30, -0.45],
        default=0.10,
    )

    amount = np.exp(account_base_log_mean[acc_idx] + category_amount_shift + rng.normal(0.0, 0.60, size=n_samples))
    amount = np.round(np.clip(amount, 1.0, 15000.0), 2)

    distance_from_home_km = np.round(np.abs(rng.exponential(scale=14.0, size=n_samples)), 2)
    is_international = rng.binomial(1, p=0.06, size=n_samples)
    device_age_days = np.round(np.clip(rng.exponential(scale=180.0, size=n_samples), 0.0, 1500.0), 1)

    # Latent fraud log-odds combining realistic behavioral signals + noise
    hour_of_day = timestamp_hours % 24.0
    is_night = ((hour_of_day < 5.5) | (hour_of_day >= 23.0)).astype(float)
    rel_amount = np.log1p(amount) - account_base_log_mean[acc_idx]
    is_online = np.isin(channel, ["online", "mobile"]).astype(float)
    is_high_risk_cat = np.isin(merchant_category, ["electronics", "digital_goods", "travel"]).astype(float)
    is_new_device = (device_age_days < 10.0).astype(float)

    latent_score = (
        1.15 * rel_amount
        + 1.25 * is_night
        + 1.35 * is_international
        + 0.85 * is_online
        + 0.70 * is_high_risk_cat
        + 1.10 * is_new_device
        + 0.65 * np.log1p(distance_from_home_km / 25.0)
        + 0.90 * (is_international * is_online)
        + rng.normal(0.0, 1.15, size=n_samples)
    )

    # Calibrate intercept via quantile so realized fraud rate closely matches requested fraud_rate
    threshold = float(np.quantile(latent_score, 1.0 - fraud_rate))
    is_fraud = (latent_score >= threshold).astype(int)

    # Inject subtle fraud burst behavior on flagged rows (higher amount & tighter timing)
    fraud_mask = is_fraud == 1
    n_fraud = int(fraud_mask.sum())
    if n_fraud > 0:
        amount[fraud_mask] = np.round(
            np.clip(amount[fraud_mask] * rng.uniform(1.15, 2.3, size=n_fraud), 5.0, 20000.0), 2
        )
        distance_from_home_km[fraud_mask] = np.round(
            distance_from_home_km[fraud_mask] + rng.exponential(scale=45.0, size=n_fraud), 2
        )

    df = pd.DataFrame(
        {
            "transaction_id": [f"TX_{i:06d}" for i in range(n_samples)],
            "account_id": [f"ACC_{aid}" for aid in account_ids],
            "timestamp_hours": timestamp_hours,
            "amount": amount,
            "merchant_category": merchant_category,
            "channel": channel,
            "distance_from_home_km": distance_from_home_km,
            "is_international": is_international,
            "device_age_days": device_age_days,
            "is_fraud": is_fraud,
        }
    )
    df = df.sort_values("timestamp_hours", kind="mergesort").reset_index(drop=True)
    return df


def load_transactions_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a transaction CSV file from disk and validate its contents."""
    path = Path(csv_path)
    if not path.exists():
        raise PipelineValidationError(f"Input CSV file not found: {path}")
    if not path.is_file():
        raise PipelineValidationError(f"Input path is not a file: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise PipelineValidationError(f"Failed to parse CSV file '{path}': {exc}") from exc

    return validate_transactions_df(df, require_target=True)


def validate_transactions_df(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Validate schema, value ranges, and target integrity for a transactions DataFrame.

    Args:
        df: Input DataFrame to validate.
        require_target: Whether ``is_fraud`` must be present and binary-valid.

    Returns:
        Validated copy of the DataFrame with clean dtypes.

    Raises:
        PipelineValidationError: On empty data, missing columns, invalid values, or single-class target.
    """
    if not isinstance(df, pd.DataFrame):
        raise PipelineValidationError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise PipelineValidationError("Input dataset is empty (0 rows).")

    expected = list(REQUIRED_FEATURE_COLUMNS) + ([TARGET_COLUMN] if require_target else [])
    missing_cols = [col for col in expected if col not in df.columns]
    if missing_cols:
        raise PipelineValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected at least: {', '.join(expected)}."
        )

    validated = df.copy()
    if "transaction_id" not in validated.columns:
        validated["transaction_id"] = [f"TX_{i:06d}" for i in range(len(validated))]

    numeric_cols = (
        "timestamp_hours",
        "amount",
        "distance_from_home_km",
        "is_international",
        "device_age_days",
    )
    for col in numeric_cols:
        validated[col] = pd.to_numeric(validated[col], errors="coerce")
        if np.isinf(validated[col].dropna().to_numpy(dtype=float)).any():
            raise PipelineValidationError(f"Column '{col}' contains infinite values.")

    if validated["amount"].isna().any():
        raise PipelineValidationError("Column 'amount' contains missing or non-numeric values.")
    if (validated["amount"] < 0).any():
        raise PipelineValidationError("Column 'amount' cannot contain negative values.")
    if validated["timestamp_hours"].isna().any():
        raise PipelineValidationError("Column 'timestamp_hours' contains missing or non-numeric values.")
    if (validated["timestamp_hours"] < 0).any():
        raise PipelineValidationError("Column 'timestamp_hours' cannot contain negative values.")
    if (validated["distance_from_home_km"].dropna() < 0).any():
        raise PipelineValidationError("Column 'distance_from_home_km' cannot contain negative values.")
    if (validated["device_age_days"].dropna() < 0).any():
        raise PipelineValidationError("Column 'device_age_days' cannot contain negative values.")

    if validated["account_id"].isna().any():
        raise PipelineValidationError("Column 'account_id' contains missing values.")
    validated["account_id"] = validated["account_id"].astype(str)
    validated["merchant_category"] = validated["merchant_category"].fillna("unknown").astype(str)
    validated["channel"] = validated["channel"].fillna("unknown").astype(str)

    if require_target:
        target_series = pd.to_numeric(validated[TARGET_COLUMN], errors="coerce")
        if target_series.isna().any():
            raise PipelineValidationError(f"Target column '{TARGET_COLUMN}' contains missing or non-numeric values.")
        unique_values = set(target_series.unique().tolist())
        if not unique_values.issubset({0, 1, 0.0, 1.0}):
            raise PipelineValidationError(
                f"Target column '{TARGET_COLUMN}' must be binary (0/1), found values: {sorted(unique_values)}."
            )
        validated[TARGET_COLUMN] = target_series.astype(int)
        class_counts = validated[TARGET_COLUMN].value_counts().to_dict()
        if len(class_counts) < 2:
            raise PipelineValidationError(
                f"Target column '{TARGET_COLUMN}' must contain both classes (0 and 1); found counts: {class_counts}."
            )
        if class_counts.get(1, 0) < 2 or class_counts.get(0, 0) < 2:
            raise PipelineValidationError(
                f"Both classes need at least 2 samples for stratified splitting/CV; found counts: {class_counts}."
            )

    return validated
