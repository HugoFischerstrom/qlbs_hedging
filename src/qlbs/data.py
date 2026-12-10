"""Build the batch-RL dataset of (X_t, a_t, R_t, X_{t+1}) transitions.

The behaviour policy is the cost-unaware DP hedge. eta > 0 multiplies it by
U[1 - eta, 1 + eta] noise (off-policy data). The recorded portfolio values and
rewards include transaction costs when costs.k > 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CostParams, LearnerParams, MarketParams, OptionParams
from .features import BSplineBasis
from .hedging import hedge_step
from .market import MarketPaths
from .payoffs import terminal_payoff
from .portfolio import portfolio_step, rewards, rollback_portfolio, transaction_costs


@dataclass(frozen=True)
class Dataset:
    market: MarketPaths
    features: np.ndarray   # (T+1, N, M)
    actions: np.ndarray    # (N, T+1), a_T = 0
    Pi: np.ndarray         # (N, T+1), includes transaction costs
    Pi_hat: np.ndarray     # (N, T+1), demeaned across paths
    R: np.ndarray          # (N, T+1)
    gamma: float
    payoff: np.ndarray     # (N,) option payoff at maturity
    cost: np.ndarray       # (N, T+1) transaction cost paid at each date
    costs: CostParams      # cost model that generated `cost`


def build_features(market: MarketPaths, learner: LearnerParams) -> np.ndarray:
    basis = BSplineBasis(learner.n_basis, learner.spline_degree).fit(market.X)
    return basis.feature_tensor(market.X)


def reference_hedges(
    market: MarketPaths,
    features: np.ndarray,
    payoff: np.ndarray,
    gamma: float,
    learner: LearnerParams,
) -> np.ndarray:
    """Cost-unaware DP hedges a*_t (N, T+1), fitted on the frictionless portfolio."""
    N, T = market.n_paths, market.n_steps
    actions = np.zeros((N, T + 1))
    Pi = payoff.copy()
    for t in range(T - 1, -1, -1):
        a_t = hedge_step(
            features[t],
            market.delta_S_hat[:, t],
            market.delta_S[:, t],
            Pi - Pi.mean(),
            gamma=gamma,
            risk_lambda=learner.risk_lambda,
            reg_param=learner.reg_param,
            hedge_coef=learner.hedge_coef,
        )
        actions[:, t] = a_t
        Pi = portfolio_step(Pi, a_t, market.delta_S[:, t], gamma)
    return actions


def make_dataset(
    market: MarketPaths,
    features: np.ndarray,
    market_params: MarketParams,
    option: OptionParams,
    learner: LearnerParams,
    rng: np.random.Generator | None = None,
    eta: float = 0.0,
    costs: CostParams | None = None,
) -> Dataset:
    """eta = 0 gives on-policy data; eta > 0 perturbs the reference hedge (requires rng)."""
    if eta > 0 and rng is None:
        raise ValueError("rng is required when eta > 0")
    costs = costs or CostParams()
    gamma = market_params.gamma
    N, T = market.n_paths, market.n_steps

    payoff = terminal_payoff(market.S[:, -1], option)
    actions = reference_hedges(market, features, payoff, gamma, learner)
    if eta > 0:
        # one draw per date, drawn backwards in time as in the original notebook
        noise = np.ones((N, T + 1))
        for t in range(T - 1, -1, -1):
            noise[:, t] = rng.uniform(1 - eta, 1 + eta, size=N)
        actions = actions * noise

    cost = transaction_costs(actions, market.S, costs)
    Pi = rollback_portfolio(actions, payoff, market.delta_S, gamma, cost)
    Pi_hat = Pi - Pi.mean(axis=0, keepdims=True)
    R = rewards(actions, Pi, market.delta_S, gamma, learner.risk_lambda, cost)
    return Dataset(market, features, actions, Pi, Pi_hat, R, gamma, payoff, cost, costs)
