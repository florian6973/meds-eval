"""Methods for evaluating different types of tasks and subpopulations on a standard set of metrics.

Most metrics will be directly based on sklearn implementation, and a standard set will be defined for
binary metrics initially. (TODO: add multiclass, multilabel, regression, ... evaluation).

See
    https://scikit-learn.org/stable/api/sklearn.metrics.html
    https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics

Additionally, functionality for evaluating metrics on a per-sample vs per-subject basis is provided to
ensure balanced representation of all subjects in the dataset.

Optionally, bootstrapped percentile confidence intervals are computed at the subject (cluster bootstrap) and
row levels (see `meds_eval.bootstrap`), and metrics are reported per subgroup of categorical attributes,
subject to subject-count privacy floors (see `meds_eval.subgroups`).

TODO filtering populations based on complex user-defined criteria.
"""

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, roc_auc_score

from meds_eval.bootstrap import (
    percentile_bootstrap,
    resampling_weights,
    weighted_binary_classification_metrics,
)
from meds_eval.schema import PredictionSchema
from meds_eval.subgroups import (
    DEFAULT_MIN_CELL_SIZE,
    DEFAULT_MIN_OUTCOME_CELL_SIZE,
    SUPPRESSED_KEY,
    Subgroup,
    align_groups,
    define_subgroups,
)
from meds_eval.utils import _resample

# TODO: input processing for different types of tasks
#   detect which set of metrics to obtain based on the task and the contents of the model prediction dataframe


def _get_optional_prediction_column(predictions: pl.DataFrame, column_name: str) -> pl.Series | None:
    """Return a usable optional prediction column, if one is present."""
    if column_name not in predictions.columns:
        return None

    column = predictions[column_name]
    return None if column.is_null().all() else column


def evaluate_binary_classification(
    predictions: pl.DataFrame,
    samples_per_subject=4,
    resampling_seed=0,
    *,
    bootstrap_n_resamples: int = 0,
    bootstrap_seed: int = 0,
    bootstrap_level: float = 0.95,
    groups: pl.DataFrame | None = None,
    min_cell_size: int = DEFAULT_MIN_CELL_SIZE,
    min_outcome_cell_size: int = DEFAULT_MIN_OUTCOME_CELL_SIZE,
) -> dict[str, dict]:
    """Evaluates a set of model predictions for binary classification tasks.

    Args:
        predictions: a DataFrame following the MEDS label schema and additional columns for
        "predicted_value" and "predicted_probability".
        samples_per_subject: the number of samples to take for each unique subject_id in the dataframe for
        per-subject metrics.
        resampling_seed: random seed for resampling the dataframe.
        bootstrap_n_resamples: number of bootstrap resamples for the confidence intervals; 0 (default)
            disables bootstrapping and the "bootstrap" output key.
        bootstrap_seed: seed of the numpy random generator used for bootstrapping.
        bootstrap_level: confidence level of the percentile intervals, in (0, 1).
        groups: optional dataframe with a "subject_id" column and categorical attribute columns (one row per
            subject); when given, metrics are also reported per attribute value under "subgroups".
        min_cell_size: minimum number of subjects in a reported subgroup.
        min_outcome_cell_size: minimum number of positive and of negative subjects in a reported subgroup.
        # TODO consider adding a parameter for the metric set to evaluate

    Returns:
        A dictionary mapping the metric names to their values.
        The visual (curve-based) metrics will return the raw values needed to create the plot.

    Raises:
        ValueError: if the predictions dataframe does not contain the necessary columns, or the bootstrap or
            groups arguments are invalid.
    """
    if bootstrap_n_resamples < 0:
        raise ValueError(f"bootstrap_n_resamples must be >= 0, got {bootstrap_n_resamples}.")
    if not 0 < bootstrap_level < 1:
        raise ValueError(f"bootstrap_level must be in (0, 1), got {bootstrap_level}.")

    # Verify the dataframe schema to contain required fields for the binary classification metrics. Columns
    # the schema does not define (e.g. an `event_id` written by some models) are irrelevant to evaluation and
    # are dropped rather than rejected; mistyped columns (e.g. float64 probabilities) are cast by `align`.
    predictions = predictions.select([c for c in predictions.columns if c in PredictionSchema.columns()])
    predictions = pl.from_arrow(PredictionSchema.align(predictions.to_arrow()))

    true_values = predictions[PredictionSchema.boolean_value_name]

    predicted_values = _get_optional_prediction_column(
        predictions, PredictionSchema.predicted_boolean_value_name
    )
    predicted_probabilities = _get_optional_prediction_column(
        predictions, PredictionSchema.predicted_boolean_probability_name
    )

    resampled_predictions = _resample(
        predictions,
        sampling_column=PredictionSchema.subject_id_name,
        n_samples=samples_per_subject,
        random_seed=resampling_seed,
    )

    true_values_resampled = resampled_predictions[PredictionSchema.boolean_value_name]

    predicted_values_resampled = _get_optional_prediction_column(
        resampled_predictions, PredictionSchema.predicted_boolean_value_name
    )
    predicted_probabilities_resampled = _get_optional_prediction_column(
        resampled_predictions, PredictionSchema.predicted_boolean_probability_name
    )

    results = {
        "samples_equally_weighted": _get_binary_classification_metrics(
            true_values, predicted_values, predicted_probabilities
        ),
        "subjects_equally_weighted": _get_binary_classification_metrics(
            true_values_resampled, predicted_values_resampled, predicted_probabilities_resampled
        ),
    }

    if bootstrap_n_resamples > 0 or groups is not None:
        results.update(
            _evaluate_uncertainty_and_subgroups(
                predictions,
                predicted_values,
                predicted_probabilities,
                n_resamples=bootstrap_n_resamples,
                seed=bootstrap_seed,
                level=bootstrap_level,
                groups=groups,
                min_cell_size=min_cell_size,
                min_outcome_cell_size=min_outcome_cell_size,
            )
        )

    return results


def _evaluate_uncertainty_and_subgroups(
    predictions: pl.DataFrame,
    predicted_values: pl.Series | None,
    predicted_probabilities: pl.Series | None,
    n_resamples: int,
    seed: int,
    level: float,
    groups: pl.DataFrame | None,
    min_cell_size: int,
    min_outcome_cell_size: int,
) -> dict[str, dict]:
    """Computes the optional "bootstrap" and "subgroups" output blocks.

    All bootstrap intervals are for the sample-weighted metrics (the "samples_equally_weighted" point
    estimates). The subject-level and row-level resamples are drawn from two independent streams spawned from
    ``seed``, so each level is reproducible on its own. Subgroup intervals reuse the subject-level resamples
    of the whole population, restricted to the subgroup's rows.
    """
    y_true = predictions[PredictionSchema.boolean_value_name].to_numpy()
    y_pred = None if predicted_values is None else predicted_values.to_numpy()
    y_prob = None if predicted_probabilities is None else predicted_probabilities.to_numpy()
    subject_ids = predictions[PredictionSchema.subject_id_name].to_numpy()
    if y_prob is not None:
        # The metrics are invariant to row order, and sklearn's ranking metrics sort the scores on every call:
        # pre-sorting by score makes those repeated sorts much cheaper.
        order = np.argsort(y_prob, kind="stable")
        y_true, y_prob, subject_ids = y_true[order], y_prob[order], subject_ids[order]
        y_pred = None if y_pred is None else y_pred[order]
    _, subject_index = np.unique(subject_ids, return_inverse=True)
    n_subjects = int(subject_index.max()) + 1

    def metrics(w: np.ndarray) -> dict[str, float] | None:
        return weighted_binary_classification_metrics(y_true, y_pred, y_prob, w)

    subgroups, n_suppressed = {}, {}
    if groups is not None:
        aligned = align_groups(groups, subject_ids, PredictionSchema.subject_id_name)
        subgroups, n_suppressed = define_subgroups(
            aligned, subject_index, y_true, min_cell_size, min_outcome_cell_size
        )

    out = {}
    ci = {}
    if n_resamples > 0:
        subject_rng, row_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
        ci, n_failed_subject = percentile_bootstrap(
            _subject_level_statistics(metrics, subgroups),
            resampling_weights("subject", subject_index, n_subjects, n_resamples, subject_rng),
            level,
        )
        row_ci, n_failed_row = percentile_bootstrap(
            {"all": metrics},
            resampling_weights("row", subject_index, n_subjects, n_resamples, row_rng),
            level,
        )
        out["bootstrap"] = {
            "n_resamples": n_resamples,
            "seed": seed,
            "level": level,
            "method": "percentile",
            "ci": {"subject": ci["all"], "row": row_ci["all"]},
            "n_failed": {"subject": n_failed_subject["all"], "row": n_failed_row["all"]},
        }

    if groups is not None:
        by_attribute = {}
        for attribute, attribute_subgroups in subgroups.items():
            entries = {
                sg.value: _subgroup_entry(sg, y_true, y_pred, y_prob, ci if n_resamples > 0 else None, i)
                for i, sg in enumerate(attribute_subgroups)
            }
            entries[SUPPRESSED_KEY] = n_suppressed[attribute]
            by_attribute[attribute] = entries
        out["subgroups"] = {
            "config": {"min_cell_size": min_cell_size, "min_outcome_cell_size": min_outcome_cell_size},
            "by_attribute": by_attribute,
        }

    return out


def _subject_level_statistics(metrics, subgroups: dict[str, list[Subgroup]]) -> dict:
    """Statistics evaluated on each subject-level resample.

    These are the whole population ("all"), then every reported subgroup and its difference with its
    complement. A subgroup's result is cached so its difference does not recompute it on the same resample.
    """
    statistics = {"all": metrics}
    for attribute, attribute_subgroups in subgroups.items():
        for i, sg in enumerate(attribute_subgroups):
            cache = {}

            def group_stat(w, mask=sg.mask, cache=cache):
                cache["w"], cache["result"] = w, metrics(w * mask)
                return cache["result"]

            statistics[("group", attribute, i)] = group_stat
            if sg.complement is not None:

                def diff_stat(w, mask=sg.mask, complement=sg.complement, cache=cache):
                    group = cache["result"] if cache.get("w") is w else metrics(w * mask)
                    other = None if group is None else metrics(w * complement)
                    return None if other is None else {k: group[k] - other[k] for k in group}

                statistics[("diff", attribute, i)] = diff_stat
    return statistics


def _subgroup_entry(
    sg: Subgroup,
    y_true: np.ndarray,
    y_pred: np.ndarray | None,
    y_prob: np.ndarray | None,
    ci: dict | None,
    i: int,
) -> dict:
    """Point estimates (and subject-level CIs if bootstrapped) of a reported subgroup.

    The difference with the complement is included only if the complement also passed the privacy floors.
    """

    def point(mask: np.ndarray) -> dict:
        return _get_binary_classification_metrics(
            y_true[mask], None if y_pred is None else y_pred[mask], None if y_prob is None else y_prob[mask]
        )

    group_metrics = point(sg.mask)
    entry = {k: float(v) for k, v in group_metrics.items()}
    if ci is not None:
        entry["ci"] = {"subject": ci[("group", sg.attribute, i)]}
    if sg.complement is not None:
        complement_metrics = point(sg.complement)
        diff = {k: float(group_metrics[k] - complement_metrics[k]) for k in group_metrics}
        if ci is not None:
            diff["ci"] = {"subject": ci[("diff", sg.attribute, i)]}
        entry["difference_vs_complement"] = diff
    return entry


def _get_binary_classification_metrics(
    true_values: ArrayLike,
    predicted_values: ArrayLike | None,
    predicted_probabilities: ArrayLike | None,
) -> dict[str, float | list[ArrayLike]]:
    """Calculates a set of binary classification metrics based on the true and predicted values.

    Args:
        true_values: the true binary values
        predicted_values: the predicted binary values
        predicted_probabilities: the predicted probabilities
        TODO consider the list of metrics

    Returns:
        A dictionary mapping the metric names to their values.
        The visual (curve-based) metrics will return the raw values needed to create the plot.
    """
    results = {}

    if predicted_values is not None:
        results["binary_accuracy"] = accuracy_score(true_values, predicted_values)
        results["f1_score"] = f1_score(true_values, predicted_values)

    if predicted_probabilities is not None:
        results["roc_auc_score"] = roc_auc_score(true_values, predicted_probabilities)
        results["average_precision_score"] = average_precision_score(true_values, predicted_probabilities)

        c = calibration_curve(true_values, predicted_probabilities, n_bins=10)
        results["calibration_error"] = np.abs(c[0] - c[1]).mean()
        results["brier_score"] = brier_score_loss(true_values, predicted_probabilities)

    return results
