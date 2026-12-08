"""Rank-2 alignment, camps, coverage, and factor spread.

The factor matrix is not centered. Column 1 is the leading uncentered axis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def align_factors(factor: np.ndarray, n_train: np.ndarray) -> np.ndarray:
    """Thin SVD of the rater-factor matrix, then a sign flip on each column.

    ``n_train`` is the number of training ratings for the rater in that row.
    The sum that sets the sign uses raters with at least five training ratings.
    """
    matrix = np.asarray(factor, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    _u, _s, vt = np.linalg.svd(matrix, full_matrices=False)
    aligned = matrix @ vt[: matrix.shape[1]].T
    counts = np.asarray(n_train)
    active = counts >= 5
    for column in range(aligned.shape[1]):
        total = float(aligned[active, column].sum()) if active.any() else 0.0
        if total < 0 or (total == 0 and aligned[np.argmax(np.abs(aligned[:, column])), column] < 0):
            aligned[:, column] *= -1
    return aligned


def camp_labels(aligned_f1: np.ndarray, n_train: np.ndarray, note_raters: list[np.ndarray]) -> list[str]:
    """mixed, one_camp, or unassigned for each note's pre-cutoff raters."""
    values = np.asarray(aligned_f1, dtype=np.float64)
    active = np.asarray(n_train) >= 5
    threshold = np.median(np.abs(values[active])) if active.any() else np.inf
    polarized = active & (np.abs(values) >= threshold)
    labels = []
    for raters in note_raters:
        chosen = polarized[raters] if len(raters) else np.array([], dtype=bool)
        signs = np.sign(values[raters][chosen]) if chosen.any() else np.array([])
        signs = signs[signs != 0]
        if len(signs) >= 2 and (signs > 0).any() and (signs < 0).any():
            labels.append("mixed")
        elif len(signs) >= 2 and ((signs > 0).all() or (signs < 0).all()):
            labels.append("one_camp")
        else:
            labels.append("unassigned")
    return labels


def coverage_values(
    aligned: np.ndarray,
    n_train: np.ndarray,
    rater_ids: list[np.ndarray],
    helpfulness: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Note-specific coverage_min and coverage_defined.

    A rater is in a quadrant only when both aligned coordinates are nonzero
    and the rater has at least five training ratings. The rate of an occupied
    quadrant is the mean coded helpfulness of this note's own ratings by
    raters in that quadrant. Fewer than two occupied quadrants stores 0, 0.
    """
    values = np.asarray(aligned, dtype=np.float64)
    counts = np.asarray(n_train)
    active = counts >= 5
    q_ok = active & (values[:, 0] != 0) & (values[:, 1] != 0)
    quadrant = np.full(len(values), -1, dtype=np.int8)
    quadrant[q_ok] = (values[q_ok, 0] > 0).astype(np.int8) + 2 * (values[q_ok, 1] > 0).astype(np.int8)
    minima = np.zeros(len(rater_ids), dtype=np.float64)
    defined = np.zeros(len(rater_ids), dtype=np.float64)
    for i, (raters, scores) in enumerate(zip(rater_ids, helpfulness)):
        if len(raters) == 0:
            continue
        q = quadrant[raters]
        rates = []
        for region in range(4):
            chosen = q == region
            if not np.any(chosen):
                continue
            rates.append(float(np.mean(scores[chosen])))
        if len(rates) >= 2:
            defined[i] = 1.0
            minima[i] = float(min(rates))
    return minima, defined


def factor_spread(aligned_f1: np.ndarray, rater_index: dict[str, int], groups: list[list[str]]) -> np.ndarray:
    """Population standard deviation of aligned column 1. Zero when fewer than two fitted raters."""
    out = np.zeros(len(groups), dtype=np.float64)
    for i, raters in enumerate(groups):
        cols = [rater_index[rater] for rater in raters if rater in rater_index]
        if len(cols) >= 2:
            out[i] = float(np.std(aligned_f1[cols], ddof=0))
    return out
