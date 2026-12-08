"""Bootstrapped percentile confidence intervals for binary classification metrics.

Rather than materialising resampled dataframes, each bootstrap resample is represented by a vector of
non-negative integer weights (how many times each row was drawn). These weights are passed as
``sample_weight`` to the sklearn metrics, which is equivalent to evaluating the metric on the resampled
dataframe but avoids copying data.

Two resampling levels are supported:

- ``"subject"``: a cluster bootstrap. Subjects are drawn with replacement and every row of a drawn subject is
  kept, i.e. the multinomial count of each subject is broadcast to all of its rows. This respects the
  correlation between rows of the same subject.
- ``"row"``: rows are drawn with replacement independently of their subject.
"""

import warnings
from collections.abc import Callable, Iterator, Mapping

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, f1_score, roc_auc_score

BOOTSTRAP_LEVELS = ("subject", "row")

MetricFn = Callable[[np.ndarray], dict[str, float] | None]


def weighted_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, sample_weight: np.ndarray | None = None, n_bins: int = 10
) -> float:
    """Mean absolute gap between observed and predicted frequencies over uniform bins, with sample weights.

    This reproduces ``sklearn.calibration.calibration_curve(..., n_bins=n_bins, strategy="uniform")``
    followed by ``np.abs(prob_true - prob_pred).mean()`` (the calibration error reported in the point
    estimates), but accepts sample weights, which ``calibration_curve`` does not.

    Args:
        y_true: binary labels.
        y_prob: predicted probabilities in [0, 1].
        sample_weight: non-negative weights; ``None`` means all ones.
        n_bins: number of uniform bins over [0, 1].

    Returns:
        The (unweighted across bins) mean absolute calibration gap over the non-empty bins.

    Raises:
        ValueError: if probabilities fall outside [0, 1].

    Examples:
        >>> from sklearn.calibration import calibration_curve
        >>> rng = np.random.default_rng(0)
        >>> y_prob = rng.uniform(size=500).astype(np.float32)
        >>> y_true = rng.uniform(size=500) < y_prob
        >>> prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        >>> bool(np.abs(prob_true - prob_pred).mean() == weighted_calibration_error(y_true, y_prob))
        True

        Integer weights are equivalent to repeating rows:

        >>> w = rng.integers(0, 3, size=500)
        >>> repeated = calibration_curve(np.repeat(y_true, w), np.repeat(y_prob, w), n_bins=10)
        >>> bool(np.isclose(np.abs(repeated[0] - repeated[1]).mean(),
        ...                 weighted_calibration_error(y_true, y_prob, w)))
        True
        >>> weighted_calibration_error(np.array([True]), np.array([1.5]))
        Traceback (most recent call last):
        ...
        ValueError: y_prob has values outside [0, 1].
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_prob.min() < 0 or y_prob.max() > 1:
        raise ValueError("y_prob has values outside [0, 1].")
    if sample_weight is None:
        sample_weight = np.ones(len(y_true), dtype=np.int64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    binids = np.searchsorted(bins[1:-1], y_prob)

    bin_sums = np.bincount(binids, weights=sample_weight * y_prob, minlength=len(bins))
    bin_true = np.bincount(binids, weights=sample_weight * y_true, minlength=len(bins))
    bin_total = np.bincount(binids, weights=sample_weight, minlength=len(bins))

    nonzero = bin_total != 0
    prob_true = bin_true[nonzero] / bin_total[nonzero]
    prob_pred = bin_sums[nonzero] / bin_total[nonzero]
    return float(np.abs(prob_true - prob_pred).mean())


def weighted_binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray | None,
    y_prob: np.ndarray | None,
    sample_weight: np.ndarray,
) -> dict[str, float] | None:
    """Computes the standard binary classification metrics under integer resampling weights.

    The metric names match those of the point estimates. Rows with zero weight are dropped before calling
    sklearn.

    Args:
        y_true: binary labels.
        y_pred: predicted labels, or ``None``.
        y_prob: predicted probabilities, or ``None``.
        sample_weight: non-negative resampling weights.

    Returns:
        A dict of metric values, or ``None`` if the weighted sample contains a single class (the metrics are
        then undefined and the resample must be skipped).

    Examples:
        >>> y_true = np.array([True, False, True, False])
        >>> y_prob = np.array([0.9, 0.2, 0.6, 0.7])
        >>> y_pred = y_prob > 0.5
        >>> metrics = weighted_binary_classification_metrics
        >>> m = metrics(y_true, y_pred, y_prob, np.array([1, 1, 1, 1]))
        >>> sorted(m)  # doctest: +NORMALIZE_WHITESPACE
        ['average_precision_score', 'binary_accuracy', 'brier_score', 'calibration_error', 'f1_score',
         'roc_auc_score']
        >>> m["binary_accuracy"], m["roc_auc_score"]
        (0.75, 0.75)

        Dropping the last row through a zero weight:

        >>> metrics(y_true, y_pred, y_prob, np.array([1, 1, 1, 0]))["roc_auc_score"]
        1.0

        A resample containing a single class is undefined:

        >>> print(metrics(y_true, y_pred, y_prob, np.array([2, 0, 1, 0])))
        None
    """
    keep = sample_weight > 0
    y = y_true[keep]
    if y.all() or not y.any():
        return None
    w = sample_weight[keep]

    results = {}
    with warnings.catch_warnings():
        # e.g. f1 with no predicted positives in a resample; the metric is still well defined (0).
        warnings.simplefilter("ignore")
        if y_pred is not None:
            yp = y_pred[keep]
            results["binary_accuracy"] = float(accuracy_score(y, yp, sample_weight=w))
            results["f1_score"] = float(f1_score(y, yp, sample_weight=w))
        if y_prob is not None:
            pp = y_prob[keep]
            results["roc_auc_score"] = float(roc_auc_score(y, pp, sample_weight=w))
            results["average_precision_score"] = float(average_precision_score(y, pp, sample_weight=w))
            results["calibration_error"] = weighted_calibration_error(y, pp, w)
            results["brier_score"] = float(brier_score_loss(y, pp, sample_weight=w))
    return results


def resampling_weights(
    level: str, subject_index: np.ndarray, n_subjects: int, n_resamples: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """Yields per-row multinomial resampling weights.

    Args:
        level: ``"subject"`` (cluster bootstrap) or ``"row"``.
        subject_index: for each row, the index in ``[0, n_subjects)`` of its subject.
        n_subjects: the number of distinct subjects.
        n_resamples: number of weight vectors to yield.
        rng: the random generator to draw from.

    Yields:
        Integer weight vectors of length ``len(subject_index)``.

    Examples:
        >>> subject_index = np.array([0, 0, 0, 1, 2])
        >>> rng = np.random.default_rng(0)
        >>> ws = list(resampling_weights("subject", subject_index, 3, 50, rng))
        >>> all(w[0] == w[1] == w[2] for w in ws)  # a subject's rows are drawn together
        True
        >>> all(w[[0, 3, 4]].sum() == 3 for w in ws)  # 3 subjects are drawn each time
        True
        >>> all(w.sum() == 5 for w in resampling_weights("row", subject_index, 3, 50, rng))
        True
        >>> next(resampling_weights("visit", subject_index, 3, 1, rng))
        Traceback (most recent call last):
        ...
        ValueError: Unknown bootstrap level 'visit'; expected one of ('subject', 'row').
    """
    if level not in BOOTSTRAP_LEVELS:
        raise ValueError(f"Unknown bootstrap level '{level}'; expected one of {BOOTSTRAP_LEVELS}.")
    n_rows = len(subject_index)
    for _ in range(n_resamples):
        if level == "subject":
            counts = np.bincount(rng.integers(0, n_subjects, n_subjects), minlength=n_subjects)
            yield counts[subject_index]
        else:
            yield np.bincount(rng.integers(0, n_rows, n_rows), minlength=n_rows)


def percentile_bootstrap(
    statistics: Mapping[str, MetricFn], weights: Iterator[np.ndarray], level: float
) -> tuple[dict[str, dict[str, list[float]]], dict[str, int]]:
    """Evaluates several statistics on the same bootstrap resamples and returns percentile intervals.

    Args:
        statistics: named functions mapping a weight vector to a dict of metric values, or to ``None`` when
            the statistic is undefined on that resample (the resample is then skipped for that statistic).
        weights: the resampling weight vectors.
        level: the confidence level, in (0, 1).

    Returns:
        A pair ``(ci, n_failed)``: for each statistic, ``ci[name]`` maps each metric to its
        ``[lower, upper]`` percentile interval (empty if every resample failed), and ``n_failed[name]`` is the
        number of skipped resamples.

    Examples:
        >>> stats = {"mean": lambda w: {"m": float(np.average([1.0, 2.0, 3.0], weights=w))},
        ...          "never": lambda w: None}
        >>> ws = [np.array([1, 1, 1]), np.array([3, 0, 0]), np.array([0, 0, 3])]
        >>> percentile_bootstrap(stats, iter(ws), 0.5)
        ({'mean': {'m': [1.5, 2.5]}, 'never': {}}, {'mean': 0, 'never': 3})
    """
    values = {name: [] for name in statistics}
    n_failed = {name: 0 for name in statistics}
    for w in weights:
        for name, fn in statistics.items():
            result = fn(w)
            if result is None:
                n_failed[name] += 1
            else:
                values[name].append(result)

    alpha = 100 * (1 - level) / 2
    ci = {}
    for name, results in values.items():
        ci[name] = {}
        if not results:
            continue
        for metric in results[0]:
            lo, hi = np.percentile([r[metric] for r in results], [alpha, 100 - alpha])
            ci[name][metric] = [float(lo), float(hi)]
    return ci, n_failed
