import numpy as np

from qlbs import pipeline
from qlbs.learners.fqi import psi_features


def test_dp_price_close_to_black_scholes(cfg, env):
    _, result = pipeline.run_dp(cfg, env)
    bs = pipeline.black_scholes(cfg)
    # discrete hedging + risk premium push QLBS slightly above BS
    assert bs - 0.1 < result.price < bs + 0.6


def test_put_hedge_is_negative_and_terminal_zero(cfg, env):
    data, _ = pipeline.run_dp(cfg, env)
    assert np.all(data.actions[:, -1] == 0)
    assert np.mean(data.actions[:, :-1]) < 0   # long put is hedged by shorting stock


def test_fqi_on_policy_matches_dp(cfg, env):
    _, dp = pipeline.run_dp(cfg, env)
    _, fqi = pipeline.run_fqi(cfg, env, eta=0.0)
    assert abs(fqi.price - dp.price) < 0.05


def test_fqi_off_policy_recovers_price(cfg, env):
    _, dp = pipeline.run_dp(cfg, env)
    _, fqi = pipeline.run_fqi(cfg, env, eta=0.25)
    assert abs(fqi.price - dp.price) < 0.5


def test_psi_layout():
    phi = np.arange(6, dtype=float).reshape(2, 3)   # N=2, M=3
    a = np.array([2.0, -1.0])
    psi = psi_features(phi, a)
    assert psi.shape == (2, 9)
    assert np.allclose(psi[:, :3], phi)
    assert np.allclose(psi[:, 3:6], a[:, None] * phi)
    assert np.allclose(psi[:, 6:], 0.5 * a[:, None] ** 2 * phi)
