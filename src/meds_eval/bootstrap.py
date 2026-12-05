"""Subject-level bootstrap confidence intervals, and paired comparisons of two models on the same labels.

A task can have several samples per subject (hourly or sliding-window prediction times, repeated admissions),
and those samples are not independent. The resampling unit is therefore the **subject**: each replicate
draws as many subjects as the test set holds, with replacement, and every sample of a subject drawn ``m``
times gets weight ``m``. Metrics are computed with those weights (samples equally weighted within a
replicate).

The resamples are **reproducible across models**. They depend only on the seed and on the set of subjects:
subjects are taken in sorted id order, and the draws come from PCG64's raw output stream, which NumPy keeps
stable across versions (unlike ``Generator`` methods). Two models scored on the same labels with the same seed
therefore see the same subjects in replicate ``j``, and the per-replicate difference of their metrics gives a
*paired* interval: much tighter than comparing two independent intervals, because the variation that comes
from which subjects happen to be in the test set cancels out.

A string seed (e.g. ``"MIMIC-IV|mortality/in_icu/first_24h"``) is hashed, so the seed can be derived from the
dataset and task and never from the model. ``label_set_key`` fingerprints the labels (sorted subject id,
prediction time, label): only results with the same key and seed can be paired.

Examples:
    >>> from datetime import datetime
    >>> df = pl.DataFrame({
    ...     "subject_id": [1, 1, 2, 3, 3, 4, 5, 6],
    ...     "prediction_time": [datetime(2020, 1, d) for d in (1, 2, 1, 1, 2, 1, 1, 1)],
    ...     "boolean_value": [True, True, False, True, False, False, True, False],
    ...     "predicted_boolean_probability": [0.9, 0.8, 0.3, 0.6, 0.4, 0.2, 0.7, 0.5],
    ... })
    >>> a = bootstrap_binary_classification(df, n_bootstrap=200, seed="demo|task")
    >>> a["metrics"]["roc_auc_score"]["point"]
    1.0
    >>> len(a["metrics"]["roc_auc_score"]["replicates"]), a["unit"], len(a["label_set_key"])
    (200, 'subject', 16)
    >>> scores = [0.9, 0.2, 0.3, 0.6, 0.4, 0.8, 0.7, 0.5]
    >>> worse = df.with_columns(pl.Series("predicted_boolean_probability", scores))
    >>> b = bootstrap_binary_classification(worse, n_bootstrap=200, seed="demo|task")
    >>> d = paired_bootstrap_difference(a, b)
    >>> d["difference"] > 0, d["ci_lower"] <= d["difference"] <= d["ci_upper"]
    (True, True)
"""

import hashlib

import numpy as np
import polars as pl

from meds_eval.schema import PredictionSchema

BOOTSTRAP_METRICS = ("roc_auc_score", "average_precision_score", "brier_score")

_SID = PredictionSchema.subject_id_name
_TIME = PredictionSchema.prediction_time_name
_Y = PredictionSchema.boolean_value_name
_P = PredictionSchema.predicted_boolean_probability_name


def seed_to_int(seed: int | str) -> int:
    """An integer seed as is; a string seed hashed (SHA-256, first 8 bytes, big-endian).

    Examples:
        >>> seed_to_int(7)
        7
        >>> s = "MIMIC-IV|mortality/in_icu/first_24h"
        >>> seed_to_int(s) == seed_to_int(s)
        True
        >>> seed_to_int(True)
        Traceback (most recent call last):
        ...
        TypeError: seed must be an int or a str
    """
    if isinstance(seed, bool) or not isinstance(seed, int | str):
        raise TypeError("seed must be an int or a str")
    if isinstance(seed, str):
        return int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:8], "big")
    return seed


def subject_resamples(n_subjects: int, n_bootstrap: int, seed: int | str):
    """Yields, for each replicate, how many times each subject (in sorted id order) was drawn.

    Examples:
        >>> draw = lambda: [c.tolist() for c in subject_resamples(4, 2, 0)]
        >>> draw() == draw()
        True
        >>> all(c.sum() == 4 for c in subject_resamples(4, 5, "x"))
        True
    """
    bitgen = np.random.PCG64(seed_to_int(seed))
    n = np.uint64(n_subjects)
    for _ in range(n_bootstrap):
        # modulo bias is below n / 2**64: negligible for any test set
        draw = (bitgen.random_raw(n_subjects) % n).astype(np.int64)
        yield np.bincount(draw, minlength=n_subjects)


def _weighted_metrics(order_groups: np.ndarray, y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict:
    """AUROC (ties count one half), average precision (as sklearn: a step function over distinct
    thresholds) and Brier score with sample weights. ``order_groups``: index of each row's distinct score,
    in increasing order."""
    wp = np.bincount(order_groups, weights=w * y)
    wn = np.bincount(order_groups, weights=w * (1.0 - y))
    tp, tn = wp.sum(), wn.sum()
    out = {"brier_score": float((w * (p - y) ** 2).sum() / w.sum()) if w.sum() > 0 else None}
    if tp <= 0 or tn <= 0:
        return dict(out, roc_auc_score=None, average_precision_score=None)
    below = np.cumsum(wn) - wn
    out["roc_auc_score"] = float((wp * (below + 0.5 * wn)).sum() / (tp * tn))
    # thresholds from the highest score down
    ctp, cfp = np.cumsum(wp[::-1]), np.cumsum(wn[::-1])
    keep = (ctp + cfp) > 0
    out["average_precision_score"] = float(
        ((wp[::-1] / tp) * np.where(keep, ctp / np.where(keep, ctp + cfp, 1), 0)).sum()
    )
    return out


def label_set_key(predictions: pl.DataFrame) -> str:
    """16-hex fingerprint of the labels (sorted subject id, prediction time, label); scores excluded."""
    d = _prepare(predictions)
    h = hashlib.sha256()
    for c, dt in ((_SID, "<i8"), (_TIME, "<i8"), (_Y, "u1")):
        h.update(np.ascontiguousarray(d[c].to_numpy(), dtype=dt).tobytes())
    return h.hexdigest()[:16]


def _prepare(predictions: pl.DataFrame) -> pl.DataFrame:
    for c in (_SID, _TIME, _Y, _P):
        if c not in predictions.columns:
            raise ValueError(f'The model prediction dataframe does not contain the "{c}" column.')
    d = predictions.select(
        pl.col(_SID).cast(pl.Int64),
        pl.col(_TIME).cast(pl.Datetime("us")).cast(pl.Int64),
        pl.col(_Y).cast(pl.UInt8),
        pl.col(_P).cast(pl.Float64),
    ).sort([_SID, _TIME])
    if d[_Y].null_count() or d[_P].null_count() or not np.isfinite(d[_P].to_numpy()).all():
        raise ValueError("labels and predicted probabilities must be non-null and finite")
    return d


def _percentiles(values, alpha):
    ok = np.array([v for v in values if v is not None], dtype=float)
    if not len(ok):
        return None, None
    return float(np.percentile(ok, 100 * alpha / 2)), float(np.percentile(ok, 100 * (1 - alpha / 2)))


def bootstrap_binary_classification(
    predictions: pl.DataFrame, n_bootstrap: int = 1000, seed: int | str = 0, alpha: float = 0.05
) -> dict:
    """Subject-level bootstrap of AUROC, average precision and Brier score (samples equally weighted).

    Args:
        predictions: MEDS predictions with subject_id, prediction_time, boolean_value and
            predicted_boolean_probability.
        n_bootstrap: number of replicates.
        seed: int, or a string hashed into one; derive it from the dataset and task (never the model) so that
            every model scored on those labels gets the same resamples.
        alpha: the interval is the [alpha / 2, 1 - alpha / 2] percentile interval.

    Returns:
        {"n_bootstrap", "seed", "unit": "subject", "alpha", "label_set_key",
         "metrics": {metric: {"point", "ci_lower", "ci_upper", "replicates"}}}. A replicate is None when the
        resample holds a single class (AUROC / average precision undefined).
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    d = _prepare(predictions)
    _, sidx = np.unique(d[_SID].to_numpy(), return_inverse=True)
    n_subjects = int(sidx.max()) + 1 if len(sidx) else 0
    if n_subjects == 0:
        raise ValueError("no predictions")
    p = d[_P].to_numpy()
    _, groups = np.unique(p, return_inverse=True)
    y = d[_Y].to_numpy().astype(np.float64)
    point = _weighted_metrics(groups, y, p, np.ones(len(y)))
    reps = {m: [] for m in BOOTSTRAP_METRICS}
    for counts in subject_resamples(n_subjects, n_bootstrap, seed):
        r = _weighted_metrics(groups, y, p, counts[sidx].astype(np.float64))
        for m in BOOTSTRAP_METRICS:
            reps[m].append(r[m])
    metrics = {}
    for m in BOOTSTRAP_METRICS:
        lo, hi = _percentiles(reps[m], alpha)
        metrics[m] = {"point": point[m], "ci_lower": lo, "ci_upper": hi, "replicates": reps[m]}
    return {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "unit": "subject",
        "alpha": alpha,
        "label_set_key": label_set_key(predictions),
        "metrics": metrics,
    }


def paired_bootstrap_difference(a: dict, b: dict, metric: str = "roc_auc_score", alpha: float = 0.05) -> dict:
    """Paired bootstrap of metric(a) - metric(b), from two outputs of ``bootstrap_binary_classification``.

    Both must come from the same labels (``label_set_key``), seed and number of replicates, otherwise
    replicate j of each would not use the same subjects. Returns {"difference" (of the point estimates),
    "ci_lower", "ci_upper", "p_value" (two-sided: twice the smaller share of replicate differences on either
    side of 0), "n" (replicates where both are defined)}.
    """
    for k in ("label_set_key", "seed", "n_bootstrap"):
        if a.get(k) != b.get(k):
            raise ValueError(f"cannot pair: different {k}")
    ra, rb = a["metrics"][metric]["replicates"], b["metrics"][metric]["replicates"]
    diffs = [x - y for x, y in zip(ra, rb) if x is not None and y is not None]
    pa, pb = a["metrics"][metric]["point"], b["metrics"][metric]["point"]
    if not diffs or pa is None or pb is None:
        return {"difference": None, "ci_lower": None, "ci_upper": None, "p_value": None, "n": len(diffs)}
    lo, hi = _percentiles(diffs, alpha)
    dd = np.array(diffs)
    p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
    return {"difference": pa - pb, "ci_lower": lo, "ci_upper": hi, "p_value": float(p), "n": len(diffs)}


def compare_binary_classification(
    predictions_a: pl.DataFrame,
    predictions_b: pl.DataFrame,
    n_bootstrap: int = 1000,
    seed: int | str = 0,
    alpha: float = 0.05,
    metrics=BOOTSTRAP_METRICS,
) -> dict:
    """Bootstraps two models' predictions on the same labels with the same resamples and pairs them.

    Returns {metric: paired_bootstrap_difference(...)} for each metric. Raises ValueError if the two
    prediction sets do not cover the same labels.
    """
    a = bootstrap_binary_classification(predictions_a, n_bootstrap, seed, alpha)
    b = bootstrap_binary_classification(predictions_b, n_bootstrap, seed, alpha)
    return {m: paired_bootstrap_difference(a, b, m, alpha) for m in metrics}
