"""Hedge portfolio, transaction costs and reward computations."""

from __future__ import annotations

import numpy as np

from .config import CostParams


def previous_actions(actions: np.ndarray) -> np.ndarray:
    """a_{t-1} for every t, with a_{-1} = 0 (no position before t=0). Shape (N, T+1)."""
    prev = np.zeros_like(actions)
    prev[:, 1:] = actions[:, :-1]
    return prev


def transaction_costs(actions: np.ndarray, S: np.ndarray, costs: CostParams) -> np.ndarray:
    """Cost c_t paid at each date when moving from a_{t-1} to a_t. Shape (N, T+1).

    actions[:, T] is the position at maturity (0); its cost is the unwind cost,
    charged only if costs.unwind_at_maturity.
    """
    if not costs.active:
        return np.zeros_like(actions)
    traded = actions - previous_actions(actions)
    if costs.kind == "quadratic":
        c = costs.k * S * traded**2
    else:  # proportional
        c = costs.k * S * np.abs(traded)
    if not costs.unwind_at_maturity:
        c[:, -1] = 0.0
    return c


def portfolio_step(Pi_next: np.ndarray, a_t: np.ndarray, delta_S_t: np.ndarray, gamma: float,
                   cost_t: np.ndarray | float = 0.0) -> np.ndarray:
    """Pi_t = gamma * (Pi_{t+1} - a_t * delta_S_t) + c_t."""
    return gamma * (Pi_next - a_t * delta_S_t) + cost_t


def rollback_portfolio(actions: np.ndarray, payoff: np.ndarray, delta_S: np.ndarray,
                       gamma: float, cost: np.ndarray) -> np.ndarray:
    """Hedge portfolio value along each path for a fixed action array. Pi_T = payoff + c_T."""
    N, T1 = actions.shape
    Pi = np.empty((N, T1))
    Pi[:, -1] = payoff + cost[:, -1]
    for t in range(T1 - 2, -1, -1):
        Pi[:, t] = portfolio_step(Pi[:, t + 1], actions[:, t], delta_S[:, t], gamma, cost[:, t])
    return Pi


def rewards(
    actions: np.ndarray,
    Pi: np.ndarray,
    delta_S: np.ndarray,
    gamma: float,
    risk_lambda: float,
    cost: np.ndarray | None = None,
) -> np.ndarray:
    """R_t = gamma a_t dS_t - c_t - lambda Var[Pi_t];  R_T = -lambda Var[Pi_T].

    actions, Pi, cost: (N, T+1); delta_S: (N, T). Var is taken across paths.
    The terminal cost c_T is already inside Pi_T, so it is not repeated in R_T.
    """
    var_Pi = Pi.var(axis=0)
    R = np.empty_like(Pi)
    R[:, :-1] = gamma * actions[:, :-1] * delta_S - risk_lambda * var_Pi[:-1]
    if cost is not None:
        R[:, :-1] -= cost[:, :-1]
    R[:, -1] = -risk_lambda * var_Pi[-1]
    return R
