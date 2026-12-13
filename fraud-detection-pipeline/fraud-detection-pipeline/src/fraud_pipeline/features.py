"""Leak-free domain feature engineering and scikit-learn preprocessing."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from .config import PipelineValidationError
from .data import REQUIRED_FEATURE_COLUMNS

NUMERIC_ENGINEERED_FEATURES: List[str] = [
    "amount",
    "log_amount",
    "amount_to_account_ratio",
    "amount_zscore_account",
    "amount_to_category_ratio",
    "hour_of_day",
    "hour_sin",
    "hour_cos",
    "is_night",
    "is_weekend",
    "is_high_amount",
    "distance_from_home_km",
    "log_distance",
    "amount_per_km",
    "is_international",
    "device_age_days",
    "is_new_device",
    "intl_online_interaction",
    "log_tx_time_delta",
]

CATEGORICAL_FEATURES: List[str] = ["merchant_category", "channel"]


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineer behavioral, temporal, and interaction features for fraud detection.

    Training-set statistics (per-account amount mean/std, per-category median amount,
    high-amount 95th percentile, and median inter-transaction delta) are fitted only
    on the training fold to prevent data leakage.
    """

    def __init__(self, high_amount_quantile: float = 0.95) -> None:
        self.high_amount_quantile = high_amount_quantile

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TransactionFeatureEngineer":
        """Learn reference spending statistics from training transactions."""
        df = self._validate_feature_frame(X)

        self.global_amount_mean_ = float(df["amount"].mean())
        self.global_amount_std_ = float(df["amount"].std(ddof=0) or 1.0)
        self.global_amount_median_ = float(df["amount"].median())
        self.high_amount_threshold_ = float(df["amount"].quantile(self.high_amount_quantile))

        acc_stats = df.groupby("account_id")["amount"].agg(["mean", "std"]).fillna(self.global_amount_std_)
        self.account_mean_map_ = acc_stats["mean"].to_dict()
        self.account_std_map_ = acc_stats["std"].replace(0.0, self.global_amount_std_).to_dict()
        self.category_median_map_ = df.groupby("merchant_category")["amount"].median().to_dict()

        deltas = self._compute_time_deltas(df)
        valid_deltas = deltas.dropna()
        self.median_time_delta_ = float(valid_deltas.median()) if not valid_deltas.empty else 24.0
        self.feature_names_out_ = NUMERIC_ENGINEERED_FEATURES + CATEGORICAL_FEATURES
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw transaction records into engineered model features."""
        if not hasattr(self, "global_amount_mean_"):
            raise PipelineValidationError("TransactionFeatureEngineer must be fitted before calling transform().")

        df = self._validate_feature_frame(X).copy()
        amount = df["amount"].astype(float)

        acc_mean = df["account_id"].astype(str).map(self.account_mean_map_).fillna(self.global_amount_mean_)
        acc_std = df["account_id"].astype(str).map(self.account_std_map_).fillna(self.global_amount_std_)
        cat_median = (
            df["merchant_category"].astype(str).map(self.category_median_map_).fillna(self.global_amount_median_)
        )

        hour_of_day = df["timestamp_hours"].astype(float) % 24.0
        angle = 2.0 * np.pi * hour_of_day / 24.0
        distance = df["distance_from_home_km"].fillna(0.0).astype(float).clip(lower=0.0)
        device_age = df["device_age_days"].fillna(180.0).astype(float).clip(lower=0.0)
        is_intl = df["is_international"].fillna(0.0).astype(float)
        is_online_or_mobile = df["channel"].astype(str).isin(["online", "mobile"]).astype(float)
        time_delta = self._compute_time_deltas(df).fillna(self.median_time_delta_).clip(lower=0.0)

        out = pd.DataFrame(index=df.index)
        out["amount"] = amount
        out["log_amount"] = np.log1p(amount)
        out["amount_to_account_ratio"] = amount / (acc_mean + 1.0)
        out["amount_zscore_account"] = (amount - acc_mean) / (acc_std + 1.0)
        out["amount_to_category_ratio"] = amount / (cat_median + 1.0)
        out["hour_of_day"] = hour_of_day
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        out["is_night"] = ((hour_of_day < 6.0) | (hour_of_day >= 23.0)).astype(float)
        out["is_weekend"] = (((df["timestamp_hours"].astype(float) // 24.0) % 7.0) >= 5.0).astype(float)
        out["is_high_amount"] = (amount > self.high_amount_threshold_).astype(float)
        out["distance_from_home_km"] = distance
        out["log_distance"] = np.log1p(distance)
        out["amount_per_km"] = amount / (distance + 1.0)
        out["is_international"] = is_intl
        out["device_age_days"] = device_age
        out["is_new_device"] = (device_age <= 7.0).astype(float)
        out["intl_online_interaction"] = is_intl * is_online_or_mobile
        out["log_tx_time_delta"] = np.log1p(time_delta)
        out["merchant_category"] = df["merchant_category"].fillna("unknown").astype(str)
        out["channel"] = df["channel"].fillna("unknown").astype(str)
        return out

    @staticmethod
    def _compute_time_deltas(df: pd.DataFrame) -> pd.Series:
        """Compute hours since previous transaction per account while preserving row index."""
        ordered = df[["account_id", "timestamp_hours"]].sort_values("timestamp_hours", kind="mergesort")
        deltas = ordered.groupby("account_id")["timestamp_hours"].diff()
        return deltas.reindex(df.index)

    @staticmethod
    def _validate_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise PipelineValidationError(f"Expected pandas DataFrame, got {type(X).__name__}.")
        if X.empty:
            raise PipelineValidationError("Cannot engineer features on an empty DataFrame.")
        missing = [col for col in REQUIRED_FEATURE_COLUMNS if col not in X.columns]
        if missing:
            raise PipelineValidationError(f"Missing required feature column(s): {', '.join(missing)}.")
        return X


def build_column_transformer() -> ColumnTransformer:
    """Build the imputation, scaling, and one-hot encoding ColumnTransformer."""
    numeric_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_transformer = SklearnPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_ENGINEERED_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_feature_preprocessor() -> SklearnPipeline:
    """Build a standalone feature engineering + scaling/encoding sklearn Pipeline."""
    return SklearnPipeline(
        steps=[
            ("engineer", TransactionFeatureEngineer()),
            ("encode_scale", build_column_transformer()),
        ]
    )
