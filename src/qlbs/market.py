"""Monte Carlo simulation of the underlying under Black-Scholes (GBM).

All path arrays have shape (n_paths, n_steps + 1) for levels and
(n_paths, n_steps) for one-step changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MarketParams


@dataclass(frozen=True)
class MarketPaths:
    S: np.ndarray            # stock prices, (N, T+1)
    X: np.ndarray            # state variable, (N, T+1)
    delta_S: np.ndarray      # S_{t+1} - e^{r dt} S_t, (N, T)
    delta_S_hat: np.ndarray  # delta_S demeaned across paths, (N, T)

    @property
    def n_paths(self) -> int:
        return self.S.shape[0]

    @property
    def n_steps(self) -> int:
        return self.S.shape[1] - 1


def simulate_paths(params: MarketParams, rng: np.random.Generator) -> MarketPaths:
    """Simulate GBM paths and the derived quantities used by QLBS."""
    N, T, dt = params.n_paths, params.n_steps, params.dt
    drift = (params.mu - 0.5 * params.sigma**2) * dt
    shocks = params.sigma * np.sqrt(dt) * rng.standard_normal((N, T))

    log_S = np.empty((N, T + 1))
    log_S[:, 0] = np.log(params.S0)
    log_S[:, 1:] = np.log(params.S0) + np.cumsum(drift + shocks, axis=1)
    S = np.exp(log_S)

    delta_S = S[:, 1:] - np.exp(params.r * dt) * S[:, :-1]
    delta_S_hat = delta_S - delta_S.mean(axis=0, keepdims=True)

    # State variable: log-price with the deterministic drift removed
    t_grid = np.arange(T + 1) * dt
    X = log_S - (params.mu - 0.5 * params.sigma**2) * t_grid

    return MarketPaths(S=S, X=X, delta_S=delta_S, delta_S_hat=delta_S_hat)
