"""End-to-end helpers that wire market -> features -> data -> learner.

Transaction costs are read from cfg.costs everywhere, so changing `costs.k`
in the YAML config (or Config.with_k) switches them on for every experiment.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .benchmarks import bs_price
from .config import Config
from .data import Dataset, build_features, make_dataset
from .learners import CostAwareFQILearner, DPLearner, FQILearner, QResult
from .market import MarketPaths, simulate_paths
from .portfolio import rewards, rollback_portfolio, transaction_costs


@dataclass(frozen=True)
class Environment:
    market: MarketPaths
    features: np.ndarray


def build_environment(cfg: Config) -> Environment:
    rng = np.random.default_rng(cfg.seed)
    market = simulate_paths(cfg.market, rng)
    return Environment(market, build_features(market, cfg.learner))


def dataset(cfg: Config, env: Environment, eta: float, seed: int | None = None) -> Dataset:
    rng = np.random.default_rng(cfg.seed + 1 if seed is None else seed)
    return make_dataset(env.market, env.features, cfg.market, cfg.option, cfg.learner,
                        rng, eta, cfg.costs)


def run_dp(cfg: Config, env: Environment) -> tuple[Dataset, QResult]:
    """DP price of the cost-unaware reference hedge (it still pays costs if k > 0)."""
    data = dataset(cfg, env, eta=0.0)
    return data, DPLearner(cfg.learner.risk_lambda, cfg.learner.reg_param).fit(data)


def run_fqi(cfg: Config, env: Environment, eta: float, seed: int | None = None,
            action_mode: str = "dp") -> tuple[Dataset, QResult]:
    """Frictionless FQI from the course notebook (requires costs.k == 0)."""
    data = dataset(cfg, env, eta, seed)
    learner = FQILearner(cfg.learner.risk_lambda, cfg.learner.reg_param,
                         cfg.learner.hedge_coef, action_mode=action_mode)
    return data, learner.fit(data)


def run_fqi_costs(cfg: Config, env: Environment, eta: float, seed: int | None = None,
                  **learner_kwargs) -> tuple[Dataset, QResult, CostAwareFQILearner]:
    """Cost-aware FQI with the stable closed-form argmax. learner_kwargs go to CostAwareFQILearner."""
    data = dataset(cfg, env, eta, seed)
    learner = CostAwareFQILearner(cfg.learner.risk_lambda, cfg.learner.reg_param,
                                  cfg.learner.hedge_coef, **learner_kwargs)
    return data, learner.fit(data), learner


def evaluate_hedge(cfg: Config, data: Dataset, actions: np.ndarray) -> QResult:
    """Score any hedge with one common yardstick: the course QLBS value (DP regression,
    reward with cross-sectional Var[Pi_t] and transaction costs) of following `actions`.
    Use this, not each learner's own price, to compare hedging policies."""
    m = data.market
    cost = transaction_costs(actions, m.S, cfg.costs)
    Pi = rollback_portfolio(actions, data.payoff, m.delta_S, data.gamma, cost)
    R = rewards(actions, Pi, m.delta_S, data.gamma, cfg.learner.risk_lambda, cost)
    scored = replace(data, actions=actions, Pi=Pi, Pi_hat=Pi - Pi.mean(axis=0, keepdims=True), R=R, cost=cost)
    return DPLearner(cfg.learner.risk_lambda, cfg.learner.reg_param).fit(scored)


def black_scholes(cfg: Config) -> float:
    m, o = cfg.market, cfg.option
    return float(bs_price(m.S0, o.strike, m.r, m.sigma, m.maturity, o.kind))
