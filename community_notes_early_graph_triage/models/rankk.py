"""Rank-1, rank-2, and rank-3 fits for the December queue.

The objective is half the residual sum of squares, plus (lambda_i / 2) on
intercepts and (lambda_f / 2) on every factor entry. Rank 1 uses the same
2 by 2 update as ``fit_rater_terms``. Rank 2 and rank 3 use the (k+1) ridge.
The stop is a relative drop in that objective below 1e-4, or 50 epochs.
A rise restores the previous iterate. The returned factors are that
accepted iterate, and the rise is not stored in the objective history.
A held-out note solves the same ridge with rater terms frozen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import LAMBDA_F, LAMBDA_I
from community_notes_early_graph_triage.study.early_features import coded_helpfulness
from community_notes_early_graph_triage.models.matrix_factorization import _grouped_update


def objective(values, mu, i_u, i_n, f_u, f_n, u, n) -> float:
    product = np.sum(f_u[u] * f_n[n], axis=1) if f_u.ndim == 2 else f_u[u] * f_n[n]
    residual = values - (mu + i_u[u] + i_n[n] + product)
    penalty = LAMBDA_I * (np.sum(i_u ** 2) + np.sum(i_n ** 2)) + LAMBDA_F * (np.sum(f_u ** 2) + np.sum(f_n ** 2))
    return float(0.5 * np.sum(residual ** 2) + 0.5 * penalty)


def grouped_ridge(group: np.ndarray, design: np.ndarray, target: np.ndarray, n_groups: int, penalties: np.ndarray) -> np.ndarray:
    """Ridge for every group. ``penalties`` is added to the Gram diagonal."""
    k = int(design.shape[1])
    xtx = np.zeros((n_groups, k, k), dtype=np.float64)
    xty = np.zeros((n_groups, k), dtype=np.float64)
    for a in range(k):
        xty[:, a] = np.bincount(group, weights=target * design[:, a], minlength=n_groups)
        for b in range(a, k):
            both = np.bincount(group, weights=design[:, a] * design[:, b], minlength=n_groups)
            xtx[:, a, b] = both
            xtx[:, b, a] = both
        xtx[:, a, a] += penalties[a]
    return np.linalg.solve(xtx, xty[..., None]).squeeze(-1)


def _index(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    rater_ids = sorted(frame["rater_id"].astype(str).unique())
    note_ids = sorted(frame["note_id"].astype(str).unique())
    rater_index = {rater_id: i for i, rater_id in enumerate(rater_ids)}
    note_index = {note_id: i for i, note_id in enumerate(note_ids)}
    values = coded_helpfulness(frame["helpfulness"]).to_numpy(dtype=np.float64)
    u = frame["rater_id"].astype(str).map(rater_index).to_numpy()
    n = frame["note_id"].astype(str).map(note_index).to_numpy()
    return u, n, values, rater_ids, note_ids


def fit_factors_indexed(
    u: np.ndarray,
    n: np.ndarray,
    values: np.ndarray,
    n_raters: int,
    n_notes: int,
    n_factors: int,
    seed: int,
    max_epochs: int = 50,
    stop: bool = True,
    tol: float = 1e-4,
) -> dict:
    """Fit on compact indexes. Row ``i`` of the returned arrays is compact id ``i``."""
    if n_factors < 1:
        raise ValueError("n_factors starts at 1")
    mu = float(values.mean()) if len(values) else 0.0
    i_u = np.zeros(n_raters, dtype=np.float64)
    i_n = np.zeros(n_notes, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if n_factors == 1:
        f_u = rng.normal(0.0, 0.1, size=n_raters)
        f_n = np.zeros(n_notes, dtype=np.float64)
    else:
        f_u = rng.normal(0.0, 0.1, size=(n_raters, n_factors))
        f_n = np.zeros((n_notes, n_factors), dtype=np.float64)
    penalties = (LAMBDA_I, LAMBDA_F)
    pen = np.array([LAMBDA_I] + [LAMBDA_F] * n_factors, dtype=np.float64)
    previous = None
    saved = None
    accepted = 0
    history = []
    for epochs in range(1, max_epochs + 1):
        if n_factors == 1:
            i_n, f_n = _grouped_update(n, f_u[u], values - mu - i_u[u], n_notes, penalties)
            i_u, f_u = _grouped_update(u, f_n[n], values - mu - i_n[n], n_raters, penalties)
            product = f_u[u] * f_n[n]
        else:
            ones = np.ones((len(values), 1), dtype=np.float64)
            theta_n = grouped_ridge(n, np.concatenate([ones, f_u[u]], axis=1), values - mu - i_u[u], n_notes, pen)
            i_n = theta_n[:, 0].copy()
            f_n = theta_n[:, 1:].copy()
            theta_u = grouped_ridge(u, np.concatenate([ones, f_n[n]], axis=1), values - mu - i_n[n], n_raters, pen)
            i_u = theta_u[:, 0].copy()
            f_u = theta_u[:, 1:].copy()
            product = np.sum(f_u[u] * f_n[n], axis=1)
        mu = float(np.mean(values - i_u[u] - i_n[n] - product)) if len(values) else 0.0
        current = objective(values, mu, i_u, i_n, f_u, f_n, u, n)
        if stop and previous is not None and previous != 0.0:
            drop = (previous - current) / abs(previous)
            if drop < 0:
                mu, i_u, i_n, f_u, f_n = saved
                break
            history.append(current)
            accepted = epochs
            saved = (mu, i_u.copy(), i_n.copy(), f_u.copy(), f_n.copy())
            previous = current
            if drop < tol:
                break
            continue
        history.append(current)
        accepted = epochs
        saved = (mu, i_u.copy(), i_n.copy(), f_u.copy(), f_n.copy())
        previous = current
    n_train = np.bincount(u, minlength=n_raters).astype(np.int64)
    return {
        "mu": mu,
        "epochs": accepted,
        "objective": history[-1] if history else None,
        "objective_history": history,
        "i_u": i_u,
        "f_u": f_u if getattr(f_u, "ndim", 1) == 2 else np.asarray(f_u).reshape(-1, 1),
        "i_n": i_n,
        "f_n": f_n if np.ndim(f_n) == 2 else np.asarray(f_n).reshape(-1, 1),
        "n_train": n_train,
        "n_edges": int(len(values)),
    }


def fit_factors(
    frame: pd.DataFrame,
    n_factors: int,
    seed: int,
    max_epochs: int = 50,
    stop: bool = True,
    tol: float = 1e-4,
) -> dict:
    """Fit mu, intercepts, and ``n_factors`` columns on ``frame`` only."""
    u, n, values, rater_ids, note_ids = _index(frame)
    fitted = fit_factors_indexed(
        u, n, values, len(rater_ids), len(note_ids), n_factors, seed, max_epochs, stop, tol
    )
    fitted["rater_ids"] = rater_ids
    fitted["note_ids"] = note_ids
    return fitted


def rmse_edges(frame: pd.DataFrame, fit: dict) -> tuple[float, int, int]:
    """RMSE on ``frame``. A rater or note missing from the fit contributes 0.

    Returns rmse, unseen-rater edges, unseen-note edges.
    """
    if len(frame) == 0:
        return float("nan"), 0, 0
    rater_index = {rater_id: i for i, rater_id in enumerate(fit["rater_ids"])}
    note_index = {note_id: i for i, note_id in enumerate(fit["note_ids"])}
    u = frame["rater_id"].astype(str).map(rater_index)
    n = frame["note_id"].astype(str).map(note_index)
    unseen_rater = int(u.isna().sum())
    unseen_note = int(n.isna().sum())
    u_filled = u.fillna(-1).to_numpy(dtype=np.int64)
    n_filled = n.fillna(-1).to_numpy(dtype=np.int64)
    values = coded_helpfulness(frame["helpfulness"]).to_numpy(dtype=np.float64)
    i_u = np.zeros(len(frame))
    i_n = np.zeros(len(frame))
    product = np.zeros(len(frame))
    known_u = u_filled >= 0
    known_n = n_filled >= 0
    i_u[known_u] = fit["i_u"][u_filled[known_u]]
    i_n[known_n] = fit["i_n"][n_filled[known_n]]
    if known_u.any() and known_n.any():
        both = known_u & known_n
        product[both] = np.sum(fit["f_u"][u_filled[both]] * fit["f_n"][n_filled[both]], axis=1)
    residual = values - (fit["mu"] + i_u + i_n + product)
    return float(np.sqrt(np.mean(residual ** 2))), unseen_rater, unseen_note


def solve_note_terms(ratings: pd.DataFrame, fit: dict, note_ids: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Frozen-rater ridge for each requested note. Missing notes stay at 0.

    The returned intercept is the queue score. Factors are the ridge coordinates,
    not the in-sample ALS factors.
    """
    wanted = note_ids.astype(str).to_numpy()
    k = int(fit["f_u"].shape[1])
    intercept = np.zeros(len(wanted), dtype=np.float64)
    factors = np.zeros((len(wanted), k), dtype=np.float64)
    if len(ratings) == 0 or len(wanted) == 0:
        return intercept, factors
    rater_index = {rater_id: i for i, rater_id in enumerate(fit["rater_ids"])}
    frame = ratings.copy()
    frame["note_id"] = frame["note_id"].astype(str)
    frame["rater_id"] = frame["rater_id"].astype(str)
    frame = frame.loc[frame["note_id"].isin(set(wanted))]
    if len(frame) == 0:
        return intercept, factors
    position = {note_id: i for i, note_id in enumerate(wanted)}
    group = frame["note_id"].map(position).to_numpy(dtype=np.int64)
    known = frame["rater_id"].map(rater_index)
    u = known.fillna(-1).to_numpy(dtype=np.int64)
    values = coded_helpfulness(frame["helpfulness"]).to_numpy(dtype=np.float64)
    i_u = np.zeros(len(frame))
    f_u = np.zeros((len(frame), k))
    present = u >= 0
    i_u[present] = fit["i_u"][u[present]]
    f_u[present] = fit["f_u"][u[present]]
    ones = np.ones((len(frame), 1), dtype=np.float64)
    pen = np.array([LAMBDA_I] + [LAMBDA_F] * k, dtype=np.float64)
    theta = grouped_ridge(group, np.concatenate([ones, f_u], axis=1), values - fit["mu"] - i_u, len(wanted), pen)
    return theta[:, 0], theta[:, 1:]
