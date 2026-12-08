"""Tests for bootstrapped confidence intervals and privacy-floored subgroup metrics (synthetic data only)."""
import json
from datetime import datetime

import numpy as np
import polars as pl
import pytest
from omegaconf import DictConfig

from meds_eval.__main__ import main
from meds_eval.evaluate import evaluate_binary_classification
from meds_eval.schema import PredictionSchema

METRICS = {
    "binary_accuracy",
    "f1_score",
    "roc_auc_score",
    "average_precision_score",
    "calibration_error",
    "brier_score",
}


def make_predictions(
    n_subjects: int = 200, rows_per_subject: int = 3, clustered: bool = False, seed: int = 0
) -> pl.DataFrame:
    """Synthetic predictions.

    If ``clustered``, the label and (most of) the predicted probability are shared by all rows of a subject,
    so rows of a subject are strongly correlated.
    """
    rng = np.random.default_rng(seed)
    subject_ids = np.repeat(np.arange(n_subjects), rows_per_subject)
    n = len(subject_ids)
    if clustered:
        subject_label = rng.uniform(size=n_subjects) < 0.5
        subject_score = np.clip(0.5 + 0.25 * (subject_label - 0.5) + rng.normal(0, 0.2, n_subjects), 0, 1)
        labels = subject_label[subject_ids]
        probs = np.clip(subject_score[subject_ids] + rng.normal(0, 0.01, n), 0, 1)
    else:
        probs = rng.uniform(size=n)
        labels = rng.uniform(size=n) < probs
    df = pl.DataFrame(
        {
            "subject_id": subject_ids,
            "prediction_time": [datetime(2020, 1, 1)] * n,
            "boolean_value": labels,
            "predicted_boolean_value": probs > 0.5,
            "predicted_boolean_probability": probs,
        }
    )
    return pl.from_arrow(PredictionSchema.align(df.to_arrow()))


def width(interval: list[float]) -> float:
    return interval[1] - interval[0]


def test_ci_contains_point_estimate():
    predictions = make_predictions()
    result = evaluate_binary_classification(predictions, bootstrap_n_resamples=200)

    bootstrap = result["bootstrap"]
    assert {k: v for k, v in bootstrap.items() if k not in ("ci", "n_failed")} == {
        "n_resamples": 200,
        "seed": 0,
        "level": 0.95,
        "method": "percentile",
    }
    assert bootstrap["n_failed"] == {"subject": 0, "row": 0}
    for level in ("subject", "row"):
        ci = bootstrap["ci"][level]
        assert set(ci) == METRICS
        for metric, (lo, hi) in ci.items():
            assert lo <= result["samples_equally_weighted"][metric] <= hi, (level, metric)
            assert lo < hi


def test_subject_ci_wider_than_row_ci_for_clustered_subjects():
    predictions = make_predictions(n_subjects=60, rows_per_subject=20, clustered=True)
    ci = evaluate_binary_classification(predictions, bootstrap_n_resamples=300)["bootstrap"]["ci"]
    for metric in ("roc_auc_score", "average_precision_score", "brier_score", "binary_accuracy"):
        assert width(ci["subject"][metric]) >= width(ci["row"][metric]), metric
    # With 20 nearly identical rows per subject, the gap is large.
    assert width(ci["subject"]["roc_auc_score"]) > 2 * width(ci["row"]["roc_auc_score"])


def test_bootstrap_is_deterministic_given_seed():
    predictions = make_predictions(n_subjects=50)
    a = evaluate_binary_classification(predictions, bootstrap_n_resamples=50, bootstrap_seed=3)
    b = evaluate_binary_classification(predictions, bootstrap_n_resamples=50, bootstrap_seed=3)
    c = evaluate_binary_classification(predictions, bootstrap_n_resamples=50, bootstrap_seed=4)
    assert a == b
    assert a["bootstrap"]["ci"] != c["bootstrap"]["ci"]
    assert a["samples_equally_weighted"] == c["samples_equally_weighted"]


def test_no_resamples_leaves_output_unchanged():
    predictions = make_predictions(n_subjects=30)
    default = evaluate_binary_classification(predictions)
    assert set(default) == {"samples_equally_weighted", "subjects_equally_weighted"}
    assert evaluate_binary_classification(predictions, bootstrap_n_resamples=0, bootstrap_seed=7) == default

    with_bootstrap = evaluate_binary_classification(predictions, bootstrap_n_resamples=20)
    for key in default:
        assert with_bootstrap[key] == default[key]


def test_failed_resamples_are_counted():
    # 1 positive subject among 3: many subject-level resamples contain a single class.
    df = pl.DataFrame(
        {
            "subject_id": [1, 2, 3],
            "prediction_time": [datetime(2020, 1, 1)] * 3,
            "boolean_value": [True, False, False],
            "predicted_boolean_probability": [0.9, 0.1, 0.2],
        }
    )
    predictions = pl.from_arrow(PredictionSchema.align(df.to_arrow()))
    bootstrap = evaluate_binary_classification(predictions, bootstrap_n_resamples=100)["bootstrap"]
    assert 0 < bootstrap["n_failed"]["subject"] < 100
    assert 0 < bootstrap["n_failed"]["row"] < 100
    assert set(bootstrap["ci"]["subject"]) == {
        "roc_auc_score",
        "average_precision_score",
        "calibration_error",
        "brier_score",
    }


@pytest.mark.parametrize("kwargs", [{"bootstrap_n_resamples": -1}, {"bootstrap_level": 1.0}])
def test_invalid_bootstrap_arguments(kwargs):
    with pytest.raises(ValueError):
        evaluate_binary_classification(make_predictions(n_subjects=10), **kwargs)


def make_groups(n_subjects: int = 200) -> pl.DataFrame:
    """Attributes for ``make_predictions`` subjects.

    - ``sex``: two large groups, both reported.
    - ``site``: "big" (reported), "small" (5 subjects, suppressed), and "no_outcome" (40 subjects with no
      positive label once ``apply_no_outcome`` is applied, suppressed by the outcome floor).
    """
    subject_ids = np.arange(n_subjects)
    site = np.where(subject_ids < 5, "small", np.where(subject_ids < 45, "no_outcome", "big"))
    return pl.DataFrame(
        {"subject_id": subject_ids, "sex": np.where(subject_ids % 2 == 0, "F", "M"), "site": site}
    )


def apply_no_outcome(predictions: pl.DataFrame) -> pl.DataFrame:
    in_no_outcome = pl.col("subject_id").is_between(5, 44)
    return predictions.with_columns(
        pl.when(in_no_outcome).then(False).otherwise(pl.col("boolean_value")).alias("boolean_value")
    )


def test_subgroups_suppression_without_bootstrap():
    predictions = apply_no_outcome(make_predictions())
    result = evaluate_binary_classification(predictions, groups=make_groups())

    assert "bootstrap" not in result
    subgroups = result["subgroups"]
    assert subgroups["config"] == {"min_cell_size": 20, "min_outcome_cell_size": 10}
    by_attribute = subgroups["by_attribute"]
    assert set(by_attribute) == {"sex", "site"}

    assert set(by_attribute["sex"]) == {"F", "M", "<suppressed>"}
    assert by_attribute["sex"]["<suppressed>"] == 0
    female = by_attribute["sex"]["F"]
    assert set(female) == METRICS | {"difference_vs_complement"}
    assert set(female["difference_vs_complement"]) == METRICS

    # Only "big" passes the floors; its complement ("small" + "no_outcome", 45 subjects but no more than 5
    # positives) does not, so no difference is reported.
    assert set(by_attribute["site"]) == {"big", "<suppressed>"}
    assert by_attribute["site"]["<suppressed>"] == 2
    assert set(by_attribute["site"]["big"]) == METRICS

    # Point estimates match evaluating the subgroup alone.
    female_rows = predictions.filter(pl.col("subject_id") % 2 == 0)
    expected = evaluate_binary_classification(female_rows)["samples_equally_weighted"]
    assert {k: female[k] for k in METRICS} == pytest.approx(expected)

    # No counts or subject identifiers anywhere in the subgroup block.
    text = json.dumps(subgroups)
    for forbidden in ("n_subjects", "count", "n_positive", "n_failed", "small", "no_outcome"):
        assert forbidden not in text


def test_subgroups_with_bootstrap_and_floors():
    predictions = make_predictions()
    groups = make_groups()
    result = evaluate_binary_classification(predictions, groups=groups, bootstrap_n_resamples=50)
    female = result["subgroups"]["by_attribute"]["sex"]["F"]
    assert set(female["ci"]) == {"subject"}
    assert set(female["ci"]["subject"]) == METRICS
    assert set(female["difference_vs_complement"]["ci"]["subject"]) == METRICS
    lo, hi = female["ci"]["subject"]["roc_auc_score"]
    assert lo <= female["roc_auc_score"] <= hi

    # Turning on subgroups does not change the population-level bootstrap.
    alone = evaluate_binary_classification(predictions, bootstrap_n_resamples=50)
    assert alone["bootstrap"] == result["bootstrap"]

    # Raising the floor above the group sizes suppresses every group.
    strict = evaluate_binary_classification(predictions, groups=groups, min_cell_size=1000)
    assert strict["subgroups"]["by_attribute"]["sex"] == {"<suppressed>": 2}


def test_subject_without_group_is_ignored():
    predictions = make_predictions(n_subjects=100)
    groups = make_groups(100).filter(pl.col("subject_id") < 90)
    result = evaluate_binary_classification(predictions, groups=groups)
    female = result["subgroups"]["by_attribute"]["sex"]["F"]
    female_rows = predictions.filter((pl.col("subject_id") % 2 == 0) & (pl.col("subject_id") < 90))
    expected = evaluate_binary_classification(female_rows)["samples_equally_weighted"]
    assert {k: female[k] for k in METRICS} == pytest.approx(expected)


def test_cli_with_bootstrap_and_groups(tmp_path):
    predictions_path = tmp_path / "predictions.parquet"
    groups_path = tmp_path / "groups.parquet"
    output_file = tmp_path / "out" / "results.json"
    make_predictions().write_parquet(predictions_path)
    make_groups().write_parquet(groups_path)

    cfg = DictConfig(
        {
            "predictions_path": str(predictions_path),
            "output_file": str(output_file),
            "samples_per_subject": 4,
            "resampling_seed": 0,
            "bootstrap": {"n_resamples": 20, "seed": 1, "level": 0.9},
            "groups_path": str(groups_path),
            "subgroups": {"min_cell_size": 20, "min_outcome_cell_size": 10},
        }
    )
    main(cfg)
    result = json.loads(output_file.read_text())
    assert set(result) == {"samples_equally_weighted", "subjects_equally_weighted", "bootstrap", "subgroups"}
    assert result["bootstrap"]["level"] == 0.9
    assert result["bootstrap"]["n_resamples"] == 20

    cfg.bootstrap.n_resamples = 0
    cfg.groups_path = None
    main(cfg)
    result = json.loads(output_file.read_text())
    assert set(result) == {"samples_equally_weighted", "subjects_equally_weighted"}
