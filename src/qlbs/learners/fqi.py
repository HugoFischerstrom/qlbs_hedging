"""Fitted Q-Iteration for QLBS (assignment 3).

Q_t(X, a) = W_t . Psi(X, a),  Psi(X, a) = [1, a, a^2 / 2] (x) Phi(X),
so Q_t(X, a) = U0(X) + a U1(X) + a^2/2 U2(X), quadratic in the hedge.
W_t comes from the S_t / M_t regression of R_t + gamma max_a Q_{t+1} (Eq. 75).

action_mode:
  "dp"     - evaluate Q at the DP-style hedge fitted on the observed data
             (the notebook's stable choice: approximation errors do not
             propagate back through the recursion)
  "argmax" - evaluate Q at its analytic maximiser a* = -U1 / U2.
             Kept for comparison: it is ill-posed with this reward (Q has no
             real curvature in a), see learners/fqi_costs.py for the fix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data import Dataset
from ..hedging import hedge_step
from ..regression import ridge_solve
from .base import QResult, terminal_q


def action_features(a: np.ndarray) -> np.ndarray:
    """[1, a, a^2/2] for each path -> (N, 3)."""
    return np.stack([np.ones_like(a), a, 0.5 * a**2], axis=1)


def psi_features(phi_t: np.ndarray, a_t: np.ndarray) -> np.ndarray:
    """Psi(X_t, a_t) as (N, 3 * M); index k*M + m is action term k, basis m."""
    N, M = phi_t.shape
    return (action_features(a_t)[:, :, None] * phi_t[:, None, :]).reshape(N, 3 * M)


@dataclass
class FQILearner:
    risk_lambda: float
    reg_param: float = 1e-3
    hedge_coef: float = 0.0
    action_mode: str = "dp"
    clip_percentiles: tuple[float, float] = (5.0, 95.0)
    q_observed: np.ndarray | None = field(default=None, init=False, repr=False)

    def fit(self, data: Dataset) -> QResult:
        if self.action_mode not in ("dp", "argmax"):
            raise ValueError(f"unknown action_mode {self.action_mode!r}")
        if data.costs.active:
            raise ValueError("FQILearner ignores transaction costs; use CostAwareFQILearner")

        N, T1 = data.Pi.shape
        M = data.features.shape[2]
        Q_star = np.empty((N, T1))
        Q_obs = np.empty((N, T1))      # Q at the observed (noisy) action
        a_star = np.zeros((N, T1))
        Q_star[:, -1] = Q_obs[:, -1] = terminal_q(data, self.risk_lambda)

        for t in range(T1 - 2, -1, -1):
            phi = data.features[t]
            psi = psi_features(phi, data.actions[:, t])
            target = data.R[:, t] + data.gamma * Q_star[:, t + 1]
            W = ridge_solve(psi.T @ psi, psi.T @ target, self.reg_param)

            U0, U1, U2 = W.reshape(3, M) @ phi.T   # each (N,)

            if self.action_mode == "dp":
                a_t = hedge_step(
                    phi,
                    data.market.delta_S_hat[:, t],
                    data.market.delta_S[:, t],
                    data.Pi_hat[:, t + 1],
                    gamma=data.gamma,
                    risk_lambda=self.risk_lambda,
                    reg_param=self.reg_param,
                    hedge_coef=self.hedge_coef,
                )
            else:
                a_t = -U1 / U2

            a_star[:, t] = a_t
            Q_star[:, t] = U0 + a_t * U1 + 0.5 * a_t**2 * U2

            q = psi @ W
            lo, hi = np.percentile(q, self.clip_percentiles)
            Q_obs[:, t] = np.clip(q, lo, hi)

        self.q_observed = Q_obs
        return QResult(q_star=Q_star, actions=a_star)
