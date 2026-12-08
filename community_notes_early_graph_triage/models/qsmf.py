"""Block-normalized QS-MF.

Prediction is mu + alpha_i + rho_i * beta_j + gamma_i * delta_j, with rho >= 0.
The objective is the averaged one in the training procedure of Goyal, Arora,
and Goel, arXiv:2604.11224v1 equation (19). It is not their summed equation (9).
Both the closed-form steps and Adam minimize that averaged objective.
"""

from __future__ import annotations

import time

import numpy as np


LAMBDA = 0.02


def _objective(resid, alpha, rho, gamma, beta, delta, n_edges, n_raters, n_notes) -> float:
    sse = float(np.sum(resid ** 2))
    rater_pen = float(np.sum(alpha ** 2) + np.sum(gamma ** 2) + np.sum((rho - 1.0) ** 2))
    note_pen = float(np.sum(beta ** 2) + np.sum(delta ** 2))
    return sse / (2.0 * n_edges) + (LAMBDA / (2.0 * n_raters)) * rater_pen + (LAMBDA / (2.0 * n_notes)) * note_pen


def _predict(mu, alpha, rho, gamma, beta, delta, u, n) -> np.ndarray:
    return mu + alpha[u] + rho[u] * beta[n] + gamma[u] * delta[n]


def _adam(param, grad, moment, velocity, step, lr):
    grad = np.clip(grad, -1.0, 1.0)
    moment[:] = 0.9 * moment + 0.1 * grad
    velocity[:] = 0.999 * velocity + 0.001 * (grad * grad)
    step += 1
    mhat = moment / (1 - 0.9 ** step)
    vhat = velocity / (1 - 0.999 ** step)
    param -= lr * mhat / (np.sqrt(vhat) + 1e-8)
    return step


def _note_block(u, n, values, mu, alpha, rho, gamma, n_notes, penalty):
    target = values - mu - alpha[u]
    x1 = rho[u]
    x2 = gamma[u]
    s11 = np.bincount(n, weights=x1 * x1, minlength=n_notes) + penalty
    s22 = np.bincount(n, weights=x2 * x2, minlength=n_notes) + penalty
    s12 = np.bincount(n, weights=x1 * x2, minlength=n_notes)
    t1 = np.bincount(n, weights=target * x1, minlength=n_notes)
    t2 = np.bincount(n, weights=target * x2, minlength=n_notes)
    det = s11 * s22 - s12 * s12
    safe = np.where(np.abs(det) >= 1e-18, det, 1.0)
    present = np.abs(det) >= 1e-18
    beta = np.where(present, (s22 * t1 - s12 * t2) / safe, 0.0)
    delta = np.where(present, (s11 * t2 - s12 * t1) / safe, 0.0)
    return beta, delta


def _rho_step(u, n, values, mu, alpha, rho, gamma, beta, delta, n_raters, lam_eff):
    deideologized = values - mu - alpha[u] - gamma[u] * delta[n]
    numer = np.bincount(u, weights=beta[n] * deideologized, minlength=n_raters) + lam_eff
    denom = np.bincount(u, weights=beta[n] ** 2, minlength=n_raters) + lam_eff
    return np.maximum(0.0, numer / denom)


def fit_qsmf(rank1: dict, u: np.ndarray, n: np.ndarray, values: np.ndarray, rounds: int = 5, max_epochs: int = 1000, deadline_s: float | None = None) -> dict:
    """Five rounds on the rank-1 fitting edges. ``u`` and ``n`` index rank1 rows."""
    n_edges = int(len(values))
    n_raters = int(len(rank1["i_u"]))
    n_notes = int(len(rank1["i_n"]))
    mu = float(rank1["mu"])
    alpha = np.array(rank1["i_u"], dtype=np.float64, copy=True)
    gamma = np.array(rank1["f_u"][:, 0], dtype=np.float64, copy=True)
    beta = np.array(rank1["i_n"], dtype=np.float64, copy=True)
    delta = np.array(rank1["f_n"][:, 0], dtype=np.float64, copy=True)
    rho = np.ones(n_raters, dtype=np.float64)
    lam_eff = LAMBDA * n_edges / n_raters
    note_penalty = LAMBDA * n_edges / n_notes
    m_a = np.zeros_like(alpha)
    v_a = np.zeros_like(alpha)
    m_g = np.zeros_like(gamma)
    v_g = np.zeros_like(gamma)
    m_b = np.zeros_like(beta)
    v_b = np.zeros_like(beta)
    m_d = np.zeros_like(delta)
    v_d = np.zeros_like(delta)
    step = np.zeros(4, dtype=np.int64)
    lr = 0.1
    epochs_run = 0
    started = time.perf_counter()
    for round_index in range(rounds):
        if deadline_s is not None and time.perf_counter() - started > deadline_s:
            raise TimeoutError("timing stop")
        print(f"qsmf round {round_index + 1}", flush=True)
        beta, delta = _note_block(u, n, values, mu, alpha, rho, gamma, n_notes, note_penalty)
        rho = _rho_step(u, n, values, mu, alpha, rho, gamma, beta, delta, n_raters, lam_eff)
        previous = None
        quiet = 0
        for epoch_index in range(max_epochs):
            if deadline_s is not None and time.perf_counter() - started > deadline_s:
                raise TimeoutError("timing stop")
            pred = _predict(mu, alpha, rho, gamma, beta, delta, u, n)
            resid = pred - values
            current = _objective(resid, alpha, rho, gamma, beta, delta, n_edges, n_raters, n_notes)
            epochs_run += 1
            if epoch_index % 100 == 0:
                print(f"qsmf epoch {epoch_index} objective {current:.6f}", flush=True)
            if previous is not None and abs(previous) > 0 and abs(current - previous) / abs(previous) < 1e-6:
                quiet += 1
            else:
                quiet = 0
            if quiet >= 20:
                break
            previous = current
            inv_n = 1.0 / n_edges
            g_alpha = inv_n * np.bincount(u, weights=resid, minlength=n_raters) + (LAMBDA / n_raters) * alpha
            g_gamma = inv_n * np.bincount(u, weights=resid * delta[n], minlength=n_raters) + (LAMBDA / n_raters) * gamma
            g_beta = inv_n * np.bincount(n, weights=resid * rho[u], minlength=n_notes) + (LAMBDA / n_notes) * beta
            g_delta = inv_n * np.bincount(n, weights=resid * gamma[u], minlength=n_notes) + (LAMBDA / n_notes) * delta
            g_mu = float(np.mean(resid))
            step[0] = _adam(alpha, g_alpha, m_a, v_a, int(step[0]), lr)
            step[1] = _adam(gamma, g_gamma, m_g, v_g, int(step[1]), lr)
            step[2] = _adam(beta, g_beta, m_b, v_b, int(step[2]), lr)
            step[3] = _adam(delta, g_delta, m_d, v_d, int(step[3]), lr)
            mu -= lr * float(np.clip(g_mu, -1.0, 1.0))
    rho_bar = float(np.mean(rho))
    if rho_bar == 0.0:
        rho_bar = 1.0
    rho = rho / rho_bar
    beta = beta * rho_bar
    pred = _predict(mu, alpha, rho, gamma, beta, delta, u, n)
    final = _objective(pred - values, alpha, rho, gamma, beta, delta, n_edges, n_raters, n_notes)
    return {
        "mu": mu,
        "alpha": alpha,
        "rho": rho,
        "gamma": gamma,
        "beta": beta,
        "delta": delta,
        "rater_ids": list(rank1["rater_ids"]) if "rater_ids" in rank1 else [],
        "n_edges": n_edges,
        "n_raters": n_raters,
        "n_notes": n_notes,
        "epochs": epochs_run,
        "objective": final,
        "lambda": LAMBDA,
    }


def solve_notes(note_index: np.ndarray, rater_index: np.ndarray, values: np.ndarray, fit: dict, n_notes: int) -> np.ndarray:
    """Frozen-rater beta for each note. ``rater_index`` is -1 when the rater is absent.

    An absent rater scores as alpha 0, rho 1, and gamma 0 after normalization.
    A note with no rows stays at 0. The penalty uses the training N and J.
    """
    beta = np.zeros(n_notes, dtype=np.float64)
    if len(values) == 0:
        return beta
    known = rater_index >= 0
    alpha = np.zeros(len(values), dtype=np.float64)
    rho = np.ones(len(values), dtype=np.float64)
    gamma = np.zeros(len(values), dtype=np.float64)
    alpha[known] = fit["alpha"][rater_index[known]]
    rho[known] = fit["rho"][rater_index[known]]
    gamma[known] = fit["gamma"][rater_index[known]]
    penalty = LAMBDA * float(fit["n_edges"]) / float(fit["n_notes"])
    solved, _delta = _note_block(
        np.arange(len(values)),
        note_index,
        values,
        float(fit["mu"]),
        alpha,
        rho,
        gamma,
        n_notes,
        penalty,
    )
    beta[:] = solved
    return beta
