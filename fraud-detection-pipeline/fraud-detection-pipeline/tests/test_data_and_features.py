"""Tests for dataset generation, CSV loading, validation, and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_pipeline.config import PipelineValidationError
from fraud_pipeline.data import (
    REQUIRED_FEATURE_COLUMNS,
    generate_synthetic_transactions,
    load_transactions_csv,
    validate_transactions_df,
)
from fraud_pipeline.features import TransactionFeatureEngineer, build_feature_preprocessor


def test_generate_synthetic_transactions_normal() -> None:
    df = generate_synthetic_transactions(n_samples=600, fraud_rate=0.03, random_state=7)
    assert len(df) == 600
    for col in REQUIRED_FEATURE_COLUMNS:
        assert col in df.columns
    assert "is_fraud" in df.columns
    assert set(df["is_fraud"].unique()) == {0, 1}
    assert 0.02 <= df["is_fraud"].mean() <= 0.04
    assert (df["amount"] >= 0).all()


def test_feature_engineer_preserves_index_and_handles_unseen_entities() -> None:
    df = generate_synthetic_transactions(n_samples=300, fraud_rate=0.04, random_state=11)
    # Shuffle rows with custom non-contiguous index to verify index alignment
    train_df = df.iloc[:200].sample(frac=1.0, random_state=1).copy()
    test_df = df.iloc[200:].copy()
    test_df.loc[test_df.index[0], "account_id"] = "ACC_UNSEEN_9999"
    test_df.loc[test_df.index[0], "merchant_category"] = "cryptocurrency_new"
    test_df.loc[test_df.index[1], "amount"] = 0.0  # Zero-amount edge case

    original_cols = list(train_df.columns)
    fe = TransactionFeatureEngineer()
    fe.fit(train_df[list(REQUIRED_FEATURE_COLUMNS)])
    transformed = fe.transform(test_df[list(REQUIRED_FEATURE_COLUMNS)])

    assert list(train_df.columns) == original_cols
    assert transformed.index.equals(test_df.index)
    assert not transformed.isna().any().any()

    preprocessor = build_feature_preprocessor()
    matrix = preprocessor.fit_transform(train_df[list(REQUIRED_FEATURE_COLUMNS)])
    test_matrix = preprocessor.transform(test_df[list(REQUIRED_FEATURE_COLUMNS)])
    assert matrix.shape[0] == len(train_df)
    assert test_matrix.shape == (len(test_df), matrix.shape[1])
    assert np.isfinite(test_matrix).all()


def test_load_transactions_csv_without_transaction_id(tmp_path) -> None:
    df = generate_synthetic_transactions(n_samples=150, fraud_rate=0.04, random_state=3)
    df_no_id = df.drop(columns=["transaction_id"])
    csv_path = tmp_path / "tx.csv"
    df_no_id.to_csv(csv_path, index=False)

    loaded = load_transactions_csv(csv_path)
    assert "transaction_id" in loaded.columns
    assert len(loaded) == 150


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda d: d.iloc[0:0], "empty"),
        (lambda d: d.drop(columns=["amount"]), "Missing required column"),
        (lambda d: d.assign(amount=-5.0), "negative"),
        (lambda d: d.assign(is_fraud=0), "both classes"),
        (lambda d: d.assign(is_fraud=2), "binary"),
        (lambda d: d.assign(timestamp_hours=np.inf), "infinite"),
        (lambda d: d.assign(amount=np.nan), "missing or non-numeric"),
    ],
)
def test_validate_transactions_df_rejects_invalid_inputs(mutator, match) -> None:
    df = generate_synthetic_transactions(n_samples=120, fraud_rate=0.05, random_state=5)
    bad_df = mutator(df.copy())
    with pytest.raises(PipelineValidationError, match=match):
        validate_transactions_df(bad_df, require_target=True)


def test_load_missing_csv_and_unfitted_transformer(tmp_path) -> None:
    with pytest.raises(PipelineValidationError, match="not found"):
        load_transactions_csv(tmp_path / "does_not_exist.csv")

    df = generate_synthetic_transactions(n_samples=120, fraud_rate=0.05, random_state=9)
    fe = TransactionFeatureEngineer()
    with pytest.raises(PipelineValidationError, match="must be fitted"):
        fe.transform(df[list(REQUIRED_FEATURE_COLUMNS)])
