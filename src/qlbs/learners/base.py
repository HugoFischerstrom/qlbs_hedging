"""Common result type and interface for QLBS learners."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..data import Dataset


@dataclass(frozen=True)
class QResult:
    q_star: np.ndarray            # optimal Q-function along paths, (N, T+1)
    actions: np.ndarray           # hedge used to evaluate q_star, (N, T+1)
    cost: np.ndarray | None = None  # transaction cost paid at each date, (N, T+1)

    @property
    def price(self) -> float:
        """QLBS option price: -E[Q*_0]."""
        return float(-self.q_star[:, 0].mean())

    def expected_cost(self, gamma: float) -> float:
        """Mean present value of transaction costs per path."""
        if self.cost is None:
            return 0.0
        discount = gamma ** np.arange(self.cost.shape[1])
        return float((self.cost * discount).sum(axis=1).mean())


class Learner(Protocol):
    def fit(self, data: Dataset) -> QResult: ...


def terminal_q(data: Dataset, risk_lambda: float) -> np.ndarray:
    """Q*_T(X_T, a_T=0) = -Pi_T - lambda Var[Pi_T]."""
    Pi_T = data.Pi[:, -1]
    return -Pi_T - risk_lambda * Pi_T.var()
