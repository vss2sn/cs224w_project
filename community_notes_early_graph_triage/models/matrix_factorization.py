"""Rank-1 dict API used by ``test_pipeline.py`` and ``test_final.py``.

This is the equation family of the Community Notes scorer with one factor.
It is not the production scorer: tag weights, helpfulness filters, and the
rest of that pipeline are absent. Rater terms are fit on train-split notes
only. A ranked note's intercept is then fit from its own pre-cutoff ratings
with those rater terms frozen. The fit-check RMSE uses train-split edges that
were removed before the fit. It is not a holdout ranking metric.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import LAMBDA_F, LAMBDA_I, MF_MAX_EPOCHS, MF_TOL
from community_notes_early_graph_triage.study.early_features import coded_helpfulness


def hold_out_edges(ratings: pd.DataFrame, fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split edges before any parameter is fit. The held-out rows are not training rows."""
    rng = np.random.default_rng(seed)
    chosen = rng.random(len(ratings)) < fraction
    if len(ratings) and bool(chosen.all()):
        chosen = chosen.copy()
        chosen[0] = False
    return ratings.loc[~chosen].reset_index(drop=True), ratings.loc[chosen].reset_index(drop=True)


def edge_pairs(ratings: pd.DataFrame) -> set[tuple[str, str]]:
    return set(zip(ratings["rater_id"].astype(str), ratings["note_id"].astype(str)))


def _grouped_update(
    group_ids: np.ndarray,
    other_factor: np.ndarray,
    target: np.ndarray,
    n_groups: int,
    penalties: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Ridge intercept and factor for each group. Missing groups stay at 0.

    The 2x2 system is written with group sums so a million groups do not
    become a million Python calls.
    """
    intercept = np.zeros(n_groups, dtype=np.float64)
    factor = np.zeros(n_groups, dtype=np.float64)
    if len(group_ids) == 0:
        return intercept, factor
    counts = np.bincount(group_ids, minlength=n_groups).astype(np.float64)
    sum_other = np.bincount(group_ids, weights=other_factor, minlength=n_groups)
    sum_other_sq = np.bincount(group_ids, weights=other_factor * other_factor, minlength=n_groups)
    sum_target = np.bincount(group_ids, weights=target, minlength=n_groups)
    sum_cross = np.bincount(group_ids, weights=target * other_factor, minlength=n_groups)
    gram_00 = counts + penalties[0]
    gram_01 = sum_other
    gram_11 = sum_other_sq + penalties[1]
    det = gram_00 * gram_11 - gram_01 * gram_01
    present = (counts > 0) & (np.abs(det) >= 1e-12)
    safe = np.where(present, det, 1.0)
    intercept = np.where(present, (gram_11 * sum_target - gram_01 * sum_cross) / safe, 0.0)
    factor = np.where(present, (gram_00 * sum_cross - gram_01 * sum_target) / safe, 0.0)
    return intercept, factor


def fit_rater_terms(train: pd.DataFrame, seed: int = 0, max_epochs: int | None = None, stop: bool = True) -> dict:
    """Fit mu, rater terms, and train-split note terms by alternating least squares.

    One factor side starts from a seeded normal draw. Both sides at zero is a
    fixed point: each factor update multiplies the other side, so the product
    never leaves zero and the fit collapses to intercepts.
    """
    values = coded_helpfulness(train["helpfulness"]).to_numpy(dtype=np.float64)
    rater_ids = sorted(train["rater_id"].astype(str).unique())
    note_ids = sorted(train["note_id"].astype(str).unique())
    rater_index = {rater_id: i for i, rater_id in enumerate(rater_ids)}
    note_index = {note_id: i for i, note_id in enumerate(note_ids)}
    u = train["rater_id"].astype(str).map(rater_index).to_numpy()
    n = train["note_id"].astype(str).map(note_index).to_numpy()
    mu = float(values.mean()) if len(values) else 0.0
    i_u = np.zeros(len(rater_ids))
    f_u = np.random.default_rng(seed).normal(0.0, 0.1, size=len(rater_ids))
    i_n = np.zeros(len(note_ids))
    f_n = np.zeros(len(note_ids))
    previous = None
    epochs = 0
    penalties = (LAMBDA_I, LAMBDA_F)
    limit = MF_MAX_EPOCHS if max_epochs is None else int(max_epochs)
    for epochs in range(1, limit + 1):
        target_n = values - mu - i_u[u]
        i_n, f_n = _grouped_update(n, f_u[u], target_n, len(note_ids), penalties)
        target_u = values - mu - i_n[n]
        i_u, f_u = _grouped_update(u, f_n[n], target_u, len(rater_ids), penalties)
        mu = float(np.mean(values - i_u[u] - i_n[n] - f_u[u] * f_n[n]))
        prediction = mu + i_u[u] + i_n[n] + f_u[u] * f_n[n]
        rmse = float(np.sqrt(np.mean((values - prediction) ** 2)))
        if stop and previous is not None and previous - rmse < MF_TOL:
            break
        previous = rmse
    return {
        "mu": mu,
        "epochs": epochs,
        "i_u": {rater_id: float(i_u[index]) for rater_id, index in rater_index.items()},
        "f_u": {rater_id: float(f_u[index]) for rater_id, index in rater_index.items()},
        "i_n": {note_id: float(i_n[index]) for note_id, index in note_index.items()},
        "f_n": {note_id: float(f_n[index]) for note_id, index in note_index.items()},
    }


def note_intercepts(ratings: pd.DataFrame, mu: float, i_u: dict, f_u: dict, note_ids: pd.Series) -> pd.Series:
    """Fit i_n with rater terms frozen. A note with no ratings stays at 0."""
    intercept = pd.Series(0.0, index=note_ids.astype(str).to_numpy())
    if len(ratings) == 0:
        return intercept
    frame = ratings.copy()
    frame["note_id"] = frame["note_id"].astype(str)
    frame["rater_id"] = frame["rater_id"].astype(str)
    frame = frame.loc[frame["note_id"].isin(intercept.index)]
    frame["value"] = coded_helpfulness(frame["helpfulness"])
    frame["i_u"] = frame["rater_id"].map(i_u).fillna(0.0)
    frame["f_u"] = frame["rater_id"].map(f_u).fillna(0.0)
    if len(frame) == 0:
        return intercept
    codes, uniques = pd.factorize(frame["note_id"], sort=False)
    target = (frame["value"] - mu - frame["i_u"]).to_numpy(dtype=np.float64)
    factor = frame["f_u"].to_numpy(dtype=np.float64)
    fitted, _unused = _grouped_update(codes.astype(np.int64), factor, target, len(uniques), (LAMBDA_I, LAMBDA_F))
    intercept.loc[uniques] = fitted
    return intercept


def predict(ratings: pd.DataFrame, fit: dict) -> np.ndarray:
    i_u = ratings["rater_id"].astype(str).map(fit["i_u"]).fillna(0.0).to_numpy(dtype=np.float64)
    f_u = ratings["rater_id"].astype(str).map(fit["f_u"]).fillna(0.0).to_numpy(dtype=np.float64)
    i_n = ratings["note_id"].astype(str).map(fit["i_n"]).fillna(0.0).to_numpy(dtype=np.float64)
    f_n = ratings["note_id"].astype(str).map(fit["f_n"]).fillna(0.0).to_numpy(dtype=np.float64)
    values = coded_helpfulness(ratings["helpfulness"]).to_numpy(dtype=np.float64)
    prediction = fit["mu"] + i_u + i_n + f_u * f_n
    return values, prediction


def main() -> None:
    from community_notes_early_graph_triage.config import refuse_legacy_write

    refuse_legacy_write()


if __name__ == "__main__":
    main()
