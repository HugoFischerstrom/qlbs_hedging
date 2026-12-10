"""Optimal (risk-minimising) hedge via the A_t / B_t regression (Eq. 52 of QLBS)."""

from __future__ import annotations

import numpy as np

from .regression import ridge_solve


def hedge_step(
    phi_t: np.ndarray,
    delta_S_hat_t: np.ndarray,
    delta_S_t: np.ndarray,
    Pi_hat_next: np.ndarray,
    *,
    gamma: float,
    risk_lambda: float,
    reg_param: float,
    hedge_coef: float = 0.0,
) -> np.ndarray:
    """Fit the hedge at one time step and return a_t for every path.

    phi_t: (N, M) basis features at time t.
    hedge_coef scales the 1/(2 gamma lambda) drift term; 0 gives a pure risk hedge.
    """
    A = phi_t.T @ (phi_t * (delta_S_hat_t**2)[:, None])
    coef = hedge_coef / (2.0 * gamma * risk_lambda) if hedge_coef else 0.0
    B = phi_t.T @ (Pi_hat_next * delta_S_hat_t + coef * delta_S_t)
    weights = ridge_solve(A, B, reg_param)
    return phi_t @ weights
