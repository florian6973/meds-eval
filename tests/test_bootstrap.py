"""Subject-level bootstrap: weighted metrics equal sklearn; resamples reproducible and paired."""
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from meds_eval.bootstrap import (
    _weighted_metrics,
    bootstrap_binary_classification,
    compare_binary_classification,
    label_set_key,
    paired_bootstrap_difference,
)


def make(seed, n_subjects=150, noise=1.0, per_subject=3):
    rng = np.random.default_rng(seed)
    sid = np.repeat(np.arange(n_subjects) * 7 + 3, per_subject)
    y = np.arange(len(sid)) % 4 == 0
    p = np.round(1 / (1 + np.exp(-(1.5 * y + rng.normal(0, noise, len(sid))))), 2)  # ties
    t = [datetime(2020, 1, 1) + timedelta(hours=int(i % per_subject)) for i in range(len(sid))]
    return pl.DataFrame(
        {"subject_id": sid, "prediction_time": t, "boolean_value": y, "predicted_boolean_probability": p}
    )


@pytest.mark.parametrize("seed", range(5))
def test_weighted_metrics_equal_sklearn(seed):
    rng = np.random.default_rng(seed)
    n = 60
    y = (rng.random(n) < 0.3).astype(float)
    y[:2] = [0, 1]
    p = np.round(rng.random(n), 1)
    w = rng.integers(0, 4, n).astype(float)
    w[:2] = 1
    _, g = np.unique(p, return_inverse=True)
    r = _weighted_metrics(g, y, p, w)
    assert r["roc_auc_score"] == pytest.approx(roc_auc_score(y, p, sample_weight=w))
    assert r["average_precision_score"] == pytest.approx(average_precision_score(y, p, sample_weight=w))
    assert r["brier_score"] == pytest.approx(brier_score_loss(y, p, sample_weight=w))


def test_point_estimates_and_interval():
    df = make(0)
    b = bootstrap_binary_classification(df, n_bootstrap=300, seed="D|t")
    y, p = df["boolean_value"].to_numpy(), df["predicted_boolean_probability"].to_numpy()
    assert b["metrics"]["roc_auc_score"]["point"] == pytest.approx(roc_auc_score(y, p))
    assert b["metrics"]["average_precision_score"]["point"] == pytest.approx(average_precision_score(y, p))
    for m in b["metrics"].values():
        assert m["ci_lower"] < m["point"] < m["ci_upper"]
        assert len(m["replicates"]) == 300


def test_reproducible_and_paired():
    base = make(1, noise=0.5)
    a = bootstrap_binary_classification(base, n_bootstrap=200, seed="D|t")
    # row order does not matter
    assert a == bootstrap_binary_classification(base.sample(fraction=1.0, shuffle=True, seed=3), 200, "D|t")
    # a monotone transform of the scores has the same AUROC on any resample: identical replicates show that
    # both "models" were scored on the same subjects, replicate by replicate
    mono = base.with_columns(pl.col("predicted_boolean_probability") ** 3)
    m = bootstrap_binary_classification(mono, n_bootstrap=200, seed="D|t")
    assert m["metrics"]["roc_auc_score"]["replicates"] == pytest.approx(
        a["metrics"]["roc_auc_score"]["replicates"]
    )
    other = bootstrap_binary_classification(base, n_bootstrap=200, seed="D|other")
    assert other["metrics"]["roc_auc_score"]["replicates"] != a["metrics"]["roc_auc_score"]["replicates"]


def test_paired_interval_is_tighter_than_unpaired():
    good, bad = make(2, noise=0.6), make(2, noise=1.2)
    a = bootstrap_binary_classification(good, n_bootstrap=400, seed=11)
    b = bootstrap_binary_classification(bad, n_bootstrap=400, seed=11)
    d = paired_bootstrap_difference(a, b)
    assert d["difference"] > 0 and d["ci_lower"] > 0 and d["p_value"] < 0.05
    # an unpaired comparison (independent resamples) is wider
    b2 = bootstrap_binary_classification(bad, n_bootstrap=400, seed=12)
    un = np.array(a["metrics"]["roc_auc_score"]["replicates"]) - np.array(
        b2["metrics"]["roc_auc_score"]["replicates"]
    )
    assert d["ci_upper"] - d["ci_lower"] < np.percentile(un, 97.5) - np.percentile(un, 2.5)
    assert set(compare_binary_classification(good, bad, n_bootstrap=50, seed=11)) == {
        "roc_auc_score",
        "average_precision_score",
        "brier_score",
    }


def test_cannot_pair_different_labels_or_seeds():
    df = make(3)
    a = bootstrap_binary_classification(df, n_bootstrap=20, seed=1)
    dropped = bootstrap_binary_classification(df.slice(3), n_bootstrap=20, seed=1)
    assert label_set_key(df) != label_set_key(df.slice(3))
    with pytest.raises(ValueError, match="label_set_key"):
        paired_bootstrap_difference(a, dropped)
    with pytest.raises(ValueError, match="seed"):
        paired_bootstrap_difference(a, bootstrap_binary_classification(df, n_bootstrap=20, seed=2))


def test_single_class_resample_is_none_and_bad_input():
    df = pl.DataFrame(
        {
            "subject_id": [1, 2],
            "prediction_time": [datetime(2020, 1, 1)] * 2,
            "boolean_value": [True, False],
            "predicted_boolean_probability": [0.8, 0.2],
        }
    )
    b = bootstrap_binary_classification(df, n_bootstrap=100, seed=0)
    reps = b["metrics"]["roc_auc_score"]["replicates"]
    assert None in reps and 1.0 in reps
    with pytest.raises(ValueError, match="predicted_boolean_probability"):
        bootstrap_binary_classification(df.drop("predicted_boolean_probability"))
    with pytest.raises(ValueError, match="finite"):
        bootstrap_binary_classification(
            df.with_columns(pl.Series("predicted_boolean_probability", [None, 0.2]))
        )


def test_cli_bootstrap_option(tmp_path):
    import json

    from omegaconf import DictConfig

    from meds_eval.__main__ import main

    pred = tmp_path / "p.parquet"
    make(4).write_parquet(pred)
    out = tmp_path / "r.json"
    main(
        DictConfig(
            {
                "predictions_path": str(pred),
                "output_file": str(out),
                "samples_per_subject": 4,
                "resampling_seed": 0,
                "n_bootstrap": 50,
                "bootstrap_seed": "D|t",
            }
        )
    )
    r = json.loads(out.read_text())
    assert r["bootstrap"]["n_bootstrap"] == 50 and r["bootstrap"]["seed"] == "D|t"
    main(
        DictConfig(
            {
                "predictions_path": str(pred),
                "output_file": str(out),
                "samples_per_subject": 4,
                "resampling_seed": 0,
            }
        )
    )
    assert "bootstrap" not in json.loads(out.read_text())  # off by default: output unchanged
