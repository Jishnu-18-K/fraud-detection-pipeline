"""End-to-end integration and CLI error-handling tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fraud_pipeline.config import CostConfig, PipelineConfig, PipelineValidationError
from fraud_pipeline.data import generate_synthetic_transactions
from fraud_pipeline.pipeline import FraudDetectionPipeline, main


def test_end_to_end_pipeline_generates_reports_and_plots(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_out"
    config = PipelineConfig(
        output_dir=out_dir,
        n_synthetic_samples=500,
        fraud_rate=0.05,
        cv_folds=3,
        strategies=("baseline", "smote", "undersample"),
        models=("logistic_regression", "random_forest"),
        save_plots=True,
    )
    pipeline = FraudDetectionPipeline(config=config, cost_config=CostConfig())
    summary = pipeline.run()

    assert summary["dataset"]["total_rows"] == 500
    assert len(summary["cv_comparison"]) == 6
    assert (out_dir / "cv_comparison.csv").exists()
    assert (out_dir / "metrics_summary.json").exists()
    assert (out_dir / "synthetic_transactions.csv").exists()

    parsed = json.loads((out_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert "test_evaluation" in parsed
    assert parsed["test_evaluation"]["roc_auc"] > 0.5
    assert parsed["test_evaluation"]["pr_auc"] > 0.05

    for plot_path in summary["artifacts"]["plots"].values():
        p = Path(plot_path)
        assert p.exists() and p.stat().st_size > 1000


def test_end_to_end_custom_csv_with_zero_amount_edge_case(tmp_path: Path) -> None:
    df = generate_synthetic_transactions(n_samples=350, fraud_rate=0.05, random_state=99)
    df.loc[df.index[:5], "amount"] = 0.0
    csv_path = tmp_path / "custom.csv"
    df.to_csv(csv_path, index=False)

    out_dir = tmp_path / "csv_out"
    exit_code = main(
        [
            "--input",
            str(csv_path),
            "--output-dir",
            str(out_dir),
            "--cv-folds",
            "3",
            "--strategies",
            "baseline",
            "smote",
            "class_weight",
            "--models",
            "logistic_regression",
            "--no-plots",
        ]
    )
    assert exit_code == 0
    assert (out_dir / "metrics_summary.json").exists()


def test_cli_returns_nonzero_on_invalid_inputs(tmp_path: Path) -> None:
    missing_csv = tmp_path / "missing.csv"
    assert main(["--input", str(missing_csv)]) == 1
    assert main(["--fp-cost", "-5"]) == 1

    df = generate_synthetic_transactions(n_samples=200, fraud_rate=0.04)
    csv_path = tmp_path / "data.csv"
    df.to_csv(csv_path, index=False)

    pipeline = FraudDetectionPipeline(
        config=PipelineConfig(output_dir=tmp_path / "x", cv_folds=2, save_plots=False)
    )
    with pytest.raises(PipelineValidationError, match="not both"):
        pipeline.run(df=df, input_csv=csv_path)
