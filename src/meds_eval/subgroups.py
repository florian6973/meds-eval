"""Opt-in subgroup (fairness) evaluation with subject-count privacy floors.

The idea of evaluating every value of a set of categorical attributes (and the difference with its
complement) is a port of Vincent Jeanselme's work on the ``fairness_bootstapp`` branch of
``meds-evaluation``. This version differs in that it:

- reads the attributes from a ``groups`` table keyed by ``subject_id`` (one row per subject);
- only reports a subgroup when it contains at least ``min_cell_size`` subjects, and at least
  ``min_outcome_cell_size`` positive AND ``min_outcome_cell_size`` negative subjects. A subject counts as
  positive if any of its rows has a positive label, and as negative if any of its rows has a negative label
  (so each class is contributed by enough distinct subjects);
- pools the subgroups failing those floors into a single ``"<suppressed>"`` entry holding the number of
  suppressed subgroups, and never emits subgroup sizes or outcome counts;
- reports a difference with the complement only if the complement passes the same floors.
"""

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

DEFAULT_MIN_CELL_SIZE = 20
DEFAULT_MIN_OUTCOME_CELL_SIZE = 10
SUPPRESSED_KEY = "<suppressed>"


@dataclass
class Subgroup:
    """A subgroup that passed the privacy floors.

    Attributes:
        attribute: the name of the attribute (groups column).
        value: the attribute value, as a string.
        mask: boolean mask over prediction rows selecting the subgroup.
        complement: boolean mask over prediction rows selecting the rows with a different, non-null value of
            the attribute, or ``None`` if the complement does not pass the floors.
    """

    attribute: str
    value: str
    mask: np.ndarray
    complement: np.ndarray | None


def align_groups(
    groups: pl.DataFrame, subject_ids: np.ndarray, subject_id_col: str = "subject_id"
) -> pl.DataFrame:
    """Aligns the attribute columns of ``groups`` with the prediction rows.

    Args:
        groups: one row per subject, with ``subject_id`` and categorical attribute columns.
        subject_ids: the subject id of each prediction row.
        subject_id_col: the name of the subject id column.

    Returns:
        A dataframe with one row per prediction row (same order) and one string column per attribute; rows of
        subjects absent from ``groups`` are null.

    Raises:
        ValueError: if ``groups`` has no subject id column, no attribute column, or duplicated subjects.

    Examples:
        >>> groups = pl.DataFrame({"subject_id": [1, 2], "sex": ["F", "M"], "flag": [True, None]})
        >>> align_groups(groups, np.array([2, 1, 3, 2]))
        shape: (4, 2)
        ┌──────┬──────┐
        │ sex  ┆ flag │
        │ ---  ┆ ---  │
        │ str  ┆ str  │
        ╞══════╪══════╡
        │ M    ┆ null │
        │ F    ┆ true │
        │ null ┆ null │
        │ M    ┆ null │
        └──────┴──────┘
        >>> align_groups(pl.DataFrame({"sex": ["F"]}), np.array([1]))
        Traceback (most recent call last):
        ...
        ValueError: The groups dataframe does not contain the "subject_id" column.
        >>> align_groups(pl.DataFrame({"subject_id": [1]}), np.array([1]))
        Traceback (most recent call last):
        ...
        ValueError: The groups dataframe has no attribute column besides "subject_id".
        >>> align_groups(pl.DataFrame({"subject_id": [1, 1], "sex": ["F", "M"]}), np.array([1]))
        Traceback (most recent call last):
        ...
        ValueError: The groups dataframe must have one row per subject; found duplicated subject ids.
    """
    if subject_id_col not in groups.columns:
        raise ValueError(f'The groups dataframe does not contain the "{subject_id_col}" column.')
    attributes = [c for c in groups.columns if c != subject_id_col]
    if not attributes:
        raise ValueError(f'The groups dataframe has no attribute column besides "{subject_id_col}".')
    if groups[subject_id_col].is_duplicated().any():
        raise ValueError("The groups dataframe must have one row per subject; found duplicated subject ids.")

    row_col = "__meds_eval_row__"
    groups = groups.select(
        pl.col(subject_id_col).cast(pl.Int64), *[pl.col(a).cast(pl.Utf8) for a in attributes]
    )
    rows = (
        pl.DataFrame({subject_id_col: subject_ids}).cast({subject_id_col: pl.Int64}).with_row_index(row_col)
    )
    return rows.join(groups, on=subject_id_col, how="left").sort(row_col).select(attributes)


def round_count(n: int, base: int) -> int:
    """Rounds a count to the nearest multiple of ``base``, halves up, as ``aces_cohort_stats`` does.

    Examples:
        >>> round_count(1279, 5), round_count(132, 5), round_count(132, 1)
        (1280, 130, 132)
        >>> round_count(2, 5), round_count(3, 5)
        (0, 5)
    """
    if base <= 1:
        return int(n)
    return int(base * math.floor(n / base + 0.5))


def passes_floors(
    mask: np.ndarray,
    subject_index: np.ndarray,
    positive_subjects: np.ndarray,
    negative_subjects: np.ndarray,
    min_cell_size: int,
    min_outcome_cell_size: int,
) -> bool:
    """Whether the rows selected by ``mask`` pass the subject-count privacy floors.

    Args:
        mask: boolean mask over rows.
        subject_index: for each row, the index of its subject.
        positive_subjects: for each subject index, whether the subject has a positive label.
        negative_subjects: for each subject index, whether the subject has a negative label.
        min_cell_size: minimum number of subjects.
        min_outcome_cell_size: minimum number of positive subjects and of negative subjects.

    Returns:
        True if the selection passes all floors.

    Examples:
        >>> subject_index = np.array([0, 0, 1, 2, 3])
        >>> positive_subjects = np.array([True, False, False, True])
        >>> negative_subjects = np.array([True, True, True, False])
        >>> everything = np.ones(5, bool)
        >>> passes_floors(everything, subject_index, positive_subjects, negative_subjects, 4, 2)
        True
        >>> passes_floors(everything, subject_index, positive_subjects, negative_subjects, 5, 2)
        False
        >>> passes_floors(everything, subject_index, positive_subjects, negative_subjects, 4, 3)
        False
        >>> passes_floors(everything, subject_index, positive_subjects, ~positive_subjects, 4, 3)
        False
    """
    subjects = np.unique(subject_index[mask])
    n_positive = int(positive_subjects[subjects].sum())
    n_negative = int(negative_subjects[subjects].sum())
    return len(subjects) >= min_cell_size and min(n_positive, n_negative) >= min_outcome_cell_size


def define_subgroups(
    aligned_groups: pl.DataFrame,
    subject_index: np.ndarray,
    y_true: np.ndarray,
    min_cell_size: int = DEFAULT_MIN_CELL_SIZE,
    min_outcome_cell_size: int = DEFAULT_MIN_OUTCOME_CELL_SIZE,
) -> tuple[dict[str, list[Subgroup]], dict[str, int]]:
    """Splits the prediction rows by attribute value and applies the privacy floors.

    Args:
        aligned_groups: output of :func:`align_groups`.
        subject_index: for each row, the index of its subject in ``[0, n_subjects)``.
        y_true: the binary label of each row.
        min_cell_size: minimum number of subjects in a reported subgroup.
        min_outcome_cell_size: minimum number of positive and of negative subjects in a reported subgroup.

    Returns:
        A pair ``(subgroups, n_suppressed)`` keyed by attribute: the subgroups passing the floors, and the
        number of subgroups that did not.

    Examples:
        >>> subject_index = np.arange(6)
        >>> y_true = np.array([True, False, True, False, True, True])
        >>> aligned = pl.DataFrame({"a": ["x", "x", "y", "y", "z", None]})
        >>> subgroups, n_suppressed = define_subgroups(aligned, subject_index, y_true, 2, 1)
        >>> [(s.value, s.mask.tolist(), s.complement is not None) for s in subgroups["a"]]
        [('x', [True, True, False, False, False, False], True),
         ('y', [False, False, True, True, False, False], True)]
        >>> n_suppressed
        {'a': 1}
    """
    n_subjects = int(subject_index.max()) + 1 if len(subject_index) else 0
    y = y_true.astype(float)
    positive_subjects = np.bincount(subject_index, weights=y, minlength=n_subjects) > 0
    negative_subjects = np.bincount(subject_index, weights=1 - y, minlength=n_subjects) > 0

    def ok(mask: np.ndarray) -> bool:
        return passes_floors(
            mask, subject_index, positive_subjects, negative_subjects, min_cell_size, min_outcome_cell_size
        )

    subgroups, n_suppressed = {}, {}
    for attribute in aligned_groups.columns:
        column = aligned_groups[attribute]
        values = column.to_numpy()
        not_null = column.is_not_null().to_numpy()
        subgroups[attribute], n_suppressed[attribute] = [], 0
        for value in sorted(column.drop_nulls().unique().to_list()):
            mask = not_null & (values == value)
            if not ok(mask):
                n_suppressed[attribute] += 1
                continue
            complement = not_null & ~mask
            subgroups[attribute].append(
                Subgroup(attribute, value, mask, complement if ok(complement) else None)
            )
    return subgroups, n_suppressed
