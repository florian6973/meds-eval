"""Bootstrapped percentile confidence intervals for binary classification metrics.

Rather than materialising resampled dataframes, each bootstrap resample is represented by a vector of
non-negative integer weights (how many times each row was drawn). These weights are passed as
``sample_weight`` to the sklearn metrics, which is equivalent to evaluating the metric on the resampled
dataframe but avoids copying data.

Two resampling levels are supported:

- ``"subject"``: a cluster bootstrap. Each subject gets a count and every one of its rows gets that count.
  This respects the correlation between rows of the same subject.
- ``"row"``: each row gets its own count, independently of its subject.

Counts follow the Poisson bootstrap (scheme ``poisson-hash-v1``): a unit's count in draw ``b`` is Poisson(1),
derived deterministically from a hash of a key, the unit and ``b`` (see `poisson_counts`). Unlike a
multinomial bootstrap, a unit's count does not depend on which other units are present, so two models
evaluated separately on the same subjects get the same draws, and their per-draw metrics can be paired. The
number of units drawn varies around their number by about its square root, which is negligible at cohort
sizes.
"""

import hashlib
import math
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping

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


SCHEME = "poisson-hash-v1"
DEFAULT_KEY = "meds-dev-public-v1"

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
# Cumulative Poisson(1) probabilities P(K <= k) for k = 0..19; the tail beyond is below 1e-18.
_POISSON1_CDF = np.cumsum([math.exp(-1) / math.factorial(k) for k in range(20)])


def key_id(key: str) -> str:
    """A short public identifier of a resampling key: the first 16 hex digits of its sha256.

    Examples:
        >>> key_id("meds-dev-public-v1")
        '1f7a0165fc9baf8a'
    """
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def unit_hashes(key: str, units: Iterable[tuple]) -> np.ndarray:
    """The 64-bit base hash of each resampling unit (a subject, or a row) under ``key``.

    The hash of a unit is the first 8 bytes, read little-endian, of ``blake2b(text, digest_size=8)`` where
    ``text`` is ``key`` followed by the unit's fields, each preceded by the separator ``\x1f``, all UTF-8. A
    subject's fields are ``(subject_id,)``; a row's are ``(subject_id, prediction_time)`` with the prediction
    time in integer microseconds since the epoch. Integers are written in base 10.

    Examples:
        >>> unit_hashes("k", [(1,), (2,)]).dtype
        dtype('uint64')
        >>> bool(unit_hashes("k", [(1,)])[0] == unit_hashes("k", [(1,)])[0])
        True
        >>> bool(unit_hashes("k", [(1,)])[0] == unit_hashes("other", [(1,)])[0])
        False
    """
    out = []
    for fields in units:
        text = key + "".join("\x1f" + str(int(f)) for f in fields)
        out.append(int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little"))
    return np.array(out, dtype=np.uint64)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    z = x + _GOLDEN
    z = (z ^ (z >> np.uint64(30))) * _MIX1
    z = (z ^ (z >> np.uint64(27))) * _MIX2
    return z ^ (z >> np.uint64(31))


def poisson_counts(base: np.ndarray, b: int) -> np.ndarray:
    """The Poisson(1) count of each unit in draw ``b``.

    Draw ``b`` of a unit with base hash ``h`` takes ``x = splitmix64(h + b * 0x9E3779B97F4A7C15)`` (all modulo
    2**64), turns its top 53 bits into ``u = (x >> 11) / 2**53`` in [0, 1), and returns the smallest ``k``
    with ``u < P(K <= k)`` for ``K ~ Poisson(1)``. A unit's count depends only on the key, the unit and
    ``b``, so every model evaluated on that unit gets the same count, whatever other units it was evaluated
    on.

    Examples:
        >>> base = unit_hashes("k", [(s,) for s in range(20000)])
        >>> counts = np.stack([poisson_counts(base, b) for b in range(5)])
        >>> round(float(counts.mean()), 1), round(float(counts.var()), 1)  # Poisson(1): mean 1, variance 1
        (1.0, 1.0)
        >>> bool((poisson_counts(base[:10], 3) == counts[3, :10]).all())  # independent of the other units
        True
        >>> bool((counts[0] == counts[1]).all())
        False
    """
    with np.errstate(over="ignore"):
        x = _splitmix64(base + np.uint64(b) * _GOLDEN)
    u = (x >> np.uint64(11)).astype(np.float64) * (1.0 / 2**53)
    return np.searchsorted(_POISSON1_CDF, u, side="right").astype(np.int64)


def resampling_weights(
    level: str, subject_base: np.ndarray, subject_index: np.ndarray, row_base: np.ndarray, n_resamples: int
) -> Iterator[np.ndarray]:
    """Yields the per-row weights of draws ``0, 1, ..., n_resamples - 1``.

    Args:
        level: ``"subject"`` (each subject's count applies to all of its rows) or ``"row"``.
        subject_base: the base hash of each distinct subject (see `unit_hashes`).
        subject_index: for each row, the index of its subject in ``subject_base``.
        row_base: the base hash of each row.
        n_resamples: number of draws.

    Examples:
        >>> subject_base = unit_hashes("k", [(1,), (2,), (3,)])
        >>> subject_index = np.array([0, 0, 0, 1, 2])
        >>> row_base = unit_hashes("k", [(1, 0), (1, 1), (1, 2), (2, 0), (3, 0)])
        >>> ws = list(resampling_weights("subject", subject_base, subject_index, row_base, 50))
        >>> all(w[0] == w[1] == w[2] for w in ws)  # a subject's rows are drawn together
        True
        >>> next(resampling_weights("visit", subject_base, subject_index, row_base, 1))
        Traceback (most recent call last):
        ...
        ValueError: Unknown bootstrap level 'visit'; expected one of ('subject', 'row').
    """
    if level not in BOOTSTRAP_LEVELS:
        raise ValueError(f"Unknown bootstrap level '{level}'; expected one of {BOOTSTRAP_LEVELS}.")
    for b in range(n_resamples):
        if level == "subject":
            yield poisson_counts(subject_base, b)[subject_index]
        else:
            yield poisson_counts(row_base, b)


def percentile_bootstrap(
    statistics: Mapping[str, MetricFn], weights: Iterator[np.ndarray], level: float
) -> tuple[dict[str, dict[str, list[float]]], dict[str, int], dict[str, list[dict[str, float] | None]]]:
    """Evaluates several statistics on the same bootstrap resamples and returns percentile intervals.

    Args:
        statistics: named functions mapping a weight vector to a dict of metric values, or to ``None`` when
            the statistic is undefined on that resample (the resample is then skipped for that statistic).
        weights: the resampling weight vectors.
        level: the confidence level, in (0, 1).

    Returns:
        A triple ``(ci, n_failed, draws)``: for each statistic, ``ci[name]`` maps each metric to its
        ``[lower, upper]`` percentile interval (empty if every resample failed), ``n_failed[name]`` is the
        number of skipped resamples, and ``draws[name][b]`` is the statistic's value on resample ``b``
        (``None`` if skipped), so draws stay aligned on ``b``.

    Examples:
        >>> stats = {"mean": lambda w: {"m": float(np.average([1.0, 2.0, 3.0], weights=w))},
        ...          "never": lambda w: None}
        >>> ws = [np.array([1, 1, 1]), np.array([3, 0, 0]), np.array([0, 0, 3])]
        >>> ci, n_failed, draws = percentile_bootstrap(stats, iter(ws), 0.5)
        >>> ci, n_failed
        ({'mean': {'m': [1.5, 2.5]}, 'never': {}}, {'mean': 0, 'never': 3})
        >>> draws["mean"], draws["never"]
        ([{'m': 2.0}, {'m': 1.0}, {'m': 3.0}], [None, None, None])
    """
    draws = {name: [] for name in statistics}
    n_failed = {name: 0 for name in statistics}
    for w in weights:
        for name, fn in statistics.items():
            result = fn(w)
            draws[name].append(result)
            if result is None:
                n_failed[name] += 1
    values = {name: [r for r in rs if r is not None] for name, rs in draws.items()}

    alpha = 100 * (1 - level) / 2
    ci = {}
    for name, results in values.items():
        ci[name] = {}
        if not results:
            continue
        for metric in results[0]:
            lo, hi = np.percentile([r[metric] for r in results], [alpha, 100 - alpha])
            ci[name][metric] = [float(lo), float(hi)]
    return ci, n_failed, draws
