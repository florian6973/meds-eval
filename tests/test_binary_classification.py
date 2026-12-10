"""Integration test for the binary classification evaluation process."""
import json
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
from omegaconf import DictConfig

from meds_eval.__main__ import main as binary_classification_main
from meds_eval.evaluate import evaluate_binary_classification
from meds_eval.schema import PredictionSchema
from tests import BINARY_CLASSIFICATION_SMALL_PATH, TEST_OUTPUT_FILE

SAMPLE_CONFIG = DictConfig(
    {
        "predictions_path": BINARY_CLASSIFICATION_SMALL_PATH,
        "output_file": TEST_OUTPUT_FILE,
        "samples_per_subject": 4,
        "resampling_seed": 0,
    }
)


def align_pl(df: pl.DataFrame) -> pl.DataFrame:
    return pl.from_arrow(PredictionSchema.align(df.to_arrow()))


BINARY_CLASSIFICATION_SMALL = align_pl(
    pl.DataFrame(
        {
            "subject_id": [1, 2, 3],
            "prediction_time": [
                datetime(2020, 1, 1, 12, 0, 0),
                datetime(2020, 1, 1, 12, 0, 0),
                datetime(2020, 1, 1, 12, 0, 0),
            ],
            "boolean_value": [True, False, True],
            "predicted_boolean_value": [True, False, False],
            "predicted_boolean_probability": [0.9, 0.1, 0.2],
        },
    )
)

EXPECTED_OUTPUT_SMALL = {
    "samples_equally_weighted": pytest.approx(
        {
            "binary_accuracy": 0.6666666666666666,
            "f1_score": 0.6666666666666666,
            "roc_auc_score": 1.0,
            "average_precision_score": 1.0,
            "calibration_error": 0.3333333333333333,
            "brier_score": 0.22000000000000006,
        }
    ),
    "subjects_equally_weighted": pytest.approx(
        {
            "binary_accuracy": 0.6666666666666666,
            "f1_score": 0.6666666666666666,
            "roc_auc_score": 1.0,
            "average_precision_score": 1.0,
            "calibration_error": 0.3333333333333333,
            "brier_score": 0.22000000000000006,
        }
    ),
    # 3 subjects and 3 samples, rounded to multiples of 5 like aces_cohort_stats counts.
    "coverage": {"n_subjects": 5, "n_samples": 5, "round_counts": 5},
}

COVERAGE_SMALL = EXPECTED_OUTPUT_SMALL["coverage"]


def test_main_binary_classification():
    binary_classification_main(SAMPLE_CONFIG)
    # TODO potentially use temporary files
    with open(Path(SAMPLE_CONFIG.output_file)) as f:
        actual_output = json.load(f)

    assert actual_output == EXPECTED_OUTPUT_SMALL


def test_evaluate_binary_classification_small():
    actual_output = evaluate_binary_classification(BINARY_CLASSIFICATION_SMALL)
    assert actual_output == EXPECTED_OUTPUT_SMALL


def test_evaluate_binary_classification_small_null_values():
    input = align_pl(
        pl.DataFrame(
            {
                "subject_id": [1, 2, 3],
                "prediction_time": [
                    datetime(2020, 1, 1, 12, 0, 0),
                    datetime(2020, 1, 1, 12, 0, 0),
                    datetime(2020, 1, 1, 12, 0, 0),
                ],
                "boolean_value": [True, False, True],
                "predicted_boolean_value": [None, None, None],
                "predicted_boolean_probability": [0.9, 0.1, 0.2],
            },
        )
    )

    expected_output = {
        "samples_equally_weighted": pytest.approx(
            {
                "roc_auc_score": 1.0,
                "average_precision_score": 1.0,
                "calibration_error": 0.3333333333333333,
                "brier_score": 0.22000000000000006,
            }
        ),
        "subjects_equally_weighted": pytest.approx(
            {
                "roc_auc_score": 1.0,
                "average_precision_score": 1.0,
                "calibration_error": 0.3333333333333333,
                "brier_score": 0.22000000000000006,
            }
        ),
    }

    assert evaluate_binary_classification(input) == {**expected_output, "coverage": COVERAGE_SMALL}


def test_evaluate_binary_classification_without_predicted_values():
    input = BINARY_CLASSIFICATION_SMALL.drop(PredictionSchema.predicted_boolean_value_name)

    expected_output = {
        weighting: pytest.approx(
            {
                "roc_auc_score": 1.0,
                "average_precision_score": 1.0,
                "calibration_error": 0.3333333333333333,
                "brier_score": 0.22000000000000006,
            }
        )
        for weighting in ("samples_equally_weighted", "subjects_equally_weighted")
    }

    assert evaluate_binary_classification(input) == {**expected_output, "coverage": COVERAGE_SMALL}


def test_evaluate_binary_classification_small_null_probabilities():
    input = align_pl(
        pl.DataFrame(
            {
                "subject_id": [1, 2, 3],
                "prediction_time": [
                    datetime(2020, 1, 1, 12, 0, 0),
                    datetime(2020, 1, 1, 12, 0, 0),
                    datetime(2020, 1, 1, 12, 0, 0),
                ],
                "boolean_value": [True, False, True],
                "predicted_boolean_value": [True, False, False],
                "predicted_boolean_probability": [None, None, None],
            },
        )
    )

    expected_output = {
        "samples_equally_weighted": pytest.approx(
            {
                "binary_accuracy": 0.6666666666666666,
                "f1_score": 0.6666666666666666,
            }
        ),
        "subjects_equally_weighted": pytest.approx(
            {
                "binary_accuracy": 0.6666666666666666,
                "f1_score": 0.6666666666666666,
            }
        ),
    }

    assert evaluate_binary_classification(input) == {**expected_output, "coverage": COVERAGE_SMALL}


# TODO add tests for schema validation


def test_evaluate_binary_classification_extra_columns_and_float64_probabilities():
    """Model outputs (e.g. MEDS-TAB) may carry extra columns and float64 probabilities; both are accepted."""
    input = BINARY_CLASSIFICATION_SMALL.with_columns(
        pl.int_range(pl.len()).alias("event_id"),
        pl.col(PredictionSchema.predicted_boolean_probability_name).cast(pl.Float64),
    )

    assert evaluate_binary_classification(input) == evaluate_binary_classification(
        BINARY_CLASSIFICATION_SMALL
    )
