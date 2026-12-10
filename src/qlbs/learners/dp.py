"""Dynamic-programming QLBS solution (assignment 2).

Q*_t(X_t, a*_t) = sum_n omega_{nt} Phi_n(X_t), with omega_t from the
C_t / D_t regression of R_t + gamma Q*_{t+1} on the basis (Eq. 56).
Expects on-policy data, where the recorded actions are the optimal hedges.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data import Dataset
from ..regression import ridge_solve
from .base import QResult, terminal_q


@dataclass
class DPLearner:
    risk_lambda: float
    reg_param: float = 1e-3

    def fit(self, data: Dataset) -> QResult:
        N, T1 = data.Pi.shape
        Q = np.empty((N, T1))
        Q[:, -1] = terminal_q(data, self.risk_lambda)

        for t in range(T1 - 2, -1, -1):
            phi = data.features[t]
            target = data.R[:, t] + data.gamma * Q[:, t + 1]
            omega = ridge_solve(phi.T @ phi, phi.T @ target, self.reg_param)
            Q[:, t] = phi @ omega

        return QResult(q_star=Q, actions=data.actions, cost=data.cost)
