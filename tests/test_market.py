import numpy as np

from qlbs.benchmarks import bs_call, bs_put
from qlbs.config import MarketParams
from qlbs.features import BSplineBasis
from qlbs.market import simulate_paths


def test_path_shapes_and_start(env, cfg):
    N, T = cfg.market.n_paths, cfg.market.n_steps
    assert env.market.S.shape == (N, T + 1)
    assert env.market.delta_S.shape == (N, T)
    assert np.allclose(env.market.S[:, 0], cfg.market.S0)
    assert np.allclose(env.market.delta_S_hat.mean(axis=0), 0.0)


def test_terminal_mean_matches_drift():
    p = MarketParams(n_paths=200_000)
    S = simulate_paths(p, np.random.default_rng(0)).S
    expected = p.S0 * np.exp(p.mu * p.maturity)
    assert abs(S[:, -1].mean() - expected) < 0.2


def test_put_call_parity():
    S, K, r, sigma, tau = 100.0, 95.0, 0.03, 0.2, 0.75
    assert np.isclose(bs_call(S, K, r, sigma, tau) - bs_put(S, K, r, sigma, tau), S - K * np.exp(-r * tau))


def test_bspline_partition_of_unity(env):
    basis = BSplineBasis(12, 3).fit(env.market.X)
    phi = basis.transform(env.market.X)
    assert phi.shape == env.market.X.shape + (12,)
    assert np.allclose(phi.sum(axis=-1), 1.0)
    assert env.features.shape == (env.market.n_steps + 1, env.market.n_paths, 12)
