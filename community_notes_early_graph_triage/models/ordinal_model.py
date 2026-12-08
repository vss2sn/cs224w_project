"""Ordinal factorization. This fit does not rank the queue.

The summed negative log-likelihood plus the rank-1 penalties is computed in
float64. The value and the gradient passed to L-BFGS-B are that sum divided
by the number of fitting edges. A seed is valid when SciPy reports success,
including an ftol stop.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from scipy.optimize import minimize

from community_notes_early_graph_triage.config import LAMBDA_F, LAMBDA_I


def termination_class(success: bool, message: str) -> str:
    text = message.lower()
    if success:
        if "rel_reduction" in text or "ftol" in text:
            return "ftol"
        if "gradient" in text or "gtol" in text:
            return "gtol"
        return "success"
    if "iteration" in text:
        return "maxiter"
    if "evaluation" in text or "abnormal" in text:
        return "maxfun"
    return "failed"


def _pack(i_u, f_u, i_n, f_n, theta1, delta_cut) -> np.ndarray:
    return np.concatenate([i_u, f_u, i_n, f_n, np.array([theta1, delta_cut], dtype=np.float64)])


def _unpack(theta: np.ndarray, n_raters: int, n_notes: int):
    a = n_raters
    b = a + n_raters
    c = b + n_notes
    d = c + n_notes
    return theta[:a], theta[a:b], theta[b:c], theta[c:d], float(theta[d]), float(theta[d + 1])


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def initial_theta(rank1: dict, u: np.ndarray, n: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Copy rank-1 intercepts and the single factor. Do not copy mu."""
    i_u = np.array(rank1["i_u"], dtype=np.float64, copy=True)
    f_u = np.array(rank1["f_u"][:, 0], dtype=np.float64, copy=True)
    i_n = np.array(rank1["i_n"], dtype=np.float64, copy=True)
    f_n = np.array(rank1["f_n"][:, 0], dtype=np.float64, copy=True)
    eta = i_u[u] + i_n[n] + f_u[u] * f_n[n]
    c1 = float(np.clip(np.mean(y == 0), 1e-6, 1 - 1e-6))
    c2 = float(np.clip(np.mean(y <= 1), 1e-6, 1 - 1e-6))
    if c2 <= c1:
        c2 = min(1 - 1e-6, c1 + 1e-4)
    gap = _logit(c2) - _logit(c1)
    if gap <= 0:
        gap = 1e-3
    theta1 = _logit(c1) + float(np.mean(eta))
    # softplus(delta) = gap.
    delta_cut = float(np.log(np.expm1(gap))) if gap < 20 else gap
    return _pack(i_u, f_u, i_n, f_n, theta1, delta_cut)


def _loss_and_grad(theta: np.ndarray, u: np.ndarray, n: np.ndarray, y: np.ndarray, n_raters: int, n_notes: int):
    """Summed penalized NLL and its gradient, both divided by N before return."""
    i_u, f_u, i_n, f_n, theta1, delta_cut = _unpack(theta, n_raters, n_notes)
    device = torch.device("cpu")
    dtype = torch.float64
    tu = torch.tensor(u, dtype=torch.long, device=device)
    tn = torch.tensor(n, dtype=torch.long, device=device)
    ty = torch.tensor(y, dtype=torch.long, device=device)
    pi_u = torch.tensor(i_u, dtype=dtype, device=device, requires_grad=True)
    pf_u = torch.tensor(f_u, dtype=dtype, device=device, requires_grad=True)
    pi_n = torch.tensor(i_n, dtype=dtype, device=device, requires_grad=True)
    pf_n = torch.tensor(f_n, dtype=dtype, device=device, requires_grad=True)
    p_theta = torch.tensor(theta1, dtype=dtype, device=device, requires_grad=True)
    p_delta = torch.tensor(delta_cut, dtype=dtype, device=device, requires_grad=True)
    eta = pi_u[tu] + pi_n[tn] + pf_u[tu] * pf_n[tn]
    theta2 = p_theta + torch.nn.functional.softplus(p_delta)
    lower = p_theta - eta
    upper = theta2 - eta
    log_not = torch.nn.functional.logsigmoid(lower)
    log_help = torch.nn.functional.logsigmoid(-upper)
    # log(sigmoid(upper_logit) - sigmoid(lower_logit)), upper_logit > lower_logit.
    gap = (upper - lower).clamp_min(1e-12)
    log_some = -lower + torch.log1p(-torch.exp(-gap)) + torch.nn.functional.logsigmoid(upper) + torch.nn.functional.logsigmoid(lower)
    # The formula above used x=upper, y=lower in log(sigma(x)-sigma(y)) = -y + log1p(-exp(-(x-y))) + logsig(x) + logsig(y).
    log_prob = torch.where(ty == 0, log_not, torch.where(ty == 2, log_help, log_some))
    nll = -log_prob.sum()
    penalty = 0.5 * LAMBDA_I * (pi_u.square().sum() + pi_n.square().sum()) + 0.5 * LAMBDA_F * (pf_u.square().sum() + pf_n.square().sum())
    summed = nll + penalty
    summed.backward()
    n_edges = max(int(len(y)), 1)
    grad = np.concatenate(
        [
            pi_u.grad.detach().numpy(),
            pf_u.grad.detach().numpy(),
            pi_n.grad.detach().numpy(),
            pf_n.grad.detach().numpy(),
            np.array([float(p_theta.grad), float(p_delta.grad)], dtype=np.float64),
        ]
    )
    return float(summed.detach()) / n_edges, grad / n_edges, float(summed.detach()), float(np.max(np.abs(grad)))


def fit_ordinal(rank1: dict, u: np.ndarray, n: np.ndarray, y: np.ndarray, deadline_s: float | None = None) -> dict:
    n_raters = len(rank1["i_u"])
    n_notes = len(rank1["i_n"])
    start = initial_theta(rank1, u, n, y)
    started = time.perf_counter()

    def fun(theta):
        if deadline_s is not None and time.perf_counter() - started > deadline_s:
            raise TimeoutError("timing stop")
        scaled, grad, _raw, _raw_inf = _loss_and_grad(theta, u, n, y, n_raters, n_notes)
        return scaled, grad

    try:
        result = minimize(
        fun,
        start,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-8, "gtol": 1e-5, "maxls": 20, "maxiter": 100, "maxfun": 2000},
        )
    except TimeoutError:
        return {
            "success": False,
            "status": -1,
            "message": "timing stop",
            "nit": 0,
            "nfev": 0,
            "scaled_objective": None,
            "raw_summed_objective": None,
            "raw_grad_inf": None,
            "raw_grad_inf_over_n": None,
            "callback_dtype": "float64",
            "device": "cpu",
            "termination_class": "timing",
            "theta": start,
            "n_raters": n_raters,
            "n_notes": n_notes,
            "valid": False,
        }
    message = str(result.message)
    kind = termination_class(bool(result.success), message)
    scaled, _grad, raw, raw_inf = _loss_and_grad(result.x, u, n, y, n_raters, n_notes)
    n_edges = max(int(len(y)), 1)
    return {
        "success": bool(result.success),
        "status": int(result.status),
        "message": message,
        "nit": int(result.nit),
        "nfev": int(result.nfev),
        "scaled_objective": scaled,
        "raw_summed_objective": raw,
        "raw_grad_inf": raw_inf,
        "raw_grad_inf_over_n": raw_inf / n_edges,
        "callback_dtype": "float64",
        "device": "cpu",
        "termination_class": kind,
        "theta": result.x,
        "n_raters": n_raters,
        "n_notes": n_notes,
        "valid": bool(result.success),
    }


def heldout_mean_loglik(theta: np.ndarray, u: np.ndarray, n: np.ndarray, y: np.ndarray, n_raters: int, n_notes: int, rater_known: np.ndarray, note_known: np.ndarray) -> tuple[float, int, int]:
    """Mean log-likelihood. Unknown raters and notes contribute intercept 0 and factor 0."""
    i_u, f_u, i_n, f_n, theta1, delta_cut = _unpack(theta, n_raters, n_notes)
    i_u_e = np.where(rater_known, i_u[np.clip(u, 0, n_raters - 1)], 0.0)
    f_u_e = np.where(rater_known, f_u[np.clip(u, 0, n_raters - 1)], 0.0)
    i_n_e = np.where(note_known, i_n[np.clip(n, 0, max(n_notes - 1, 0))], 0.0)
    f_n_e = np.where(note_known, f_n[np.clip(n, 0, max(n_notes - 1, 0))], 0.0)
    eta = i_u_e + i_n_e + f_u_e * f_n_e
    theta2 = theta1 + float(torch.nn.functional.softplus(torch.tensor(delta_cut, dtype=torch.float64)))
    lower = theta2 * 0 + (theta1 - eta)
    upper = theta2 - eta
    log_not = -np.logaddexp(0, -lower)
    log_help = -np.logaddexp(0, upper)
    gap = np.maximum(upper - lower, 1e-12)
    log_some = -lower + np.log1p(-np.exp(-gap)) + (-np.logaddexp(0, -upper)) + (-np.logaddexp(0, -lower))
    log_prob = np.where(y == 0, log_not, np.where(y == 2, log_help, log_some))
    return float(np.mean(log_prob)), int((~rater_known).sum()), int((~note_known).sum())
