from dataclasses import replace

import numpy as np
import pytest

from qlbs import pipeline
from qlbs.config import Config, CostParams, MarketParams
from qlbs.learners import turnover
from qlbs.portfolio import transaction_costs


def test_transaction_costs_quadratic():
    a = np.array([[-0.5, -0.3, 0.0]])          # T = 2, a_T = 0
    S = np.array([[100.0, 110.0, 90.0]])
    c = transaction_costs(a, S, CostParams(k=0.01))
    assert np.allclose(c, [[0.01 * 100 * 0.25, 0.01 * 110 * 0.04, 0.01 * 90 * 0.09]])
    c_no_unwind = transaction_costs(a, S, CostParams(k=0.01, unwind_at_maturity=False))
    assert c_no_unwind[0, -1] == 0.0
    assert np.all(transaction_costs(a, S, CostParams(k=0.0)) == 0.0)


def test_k_is_read_from_yaml(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("costs:\n  k: 0.004\n")
    cfg = Config.from_yaml(path)
    assert cfg.costs.k == 0.004 and cfg.costs.active
    assert cfg.with_k(0.0).costs.active is False


def test_zero_cost_argmax_reproduces_dp(cfg, env):
    dp_data, dp = pipeline.run_dp(cfg, env)
    for eta in (0.0, 0.5):
        _, ca, _ = pipeline.run_fqi_costs(cfg, env, eta)
        assert abs(ca.price - dp.price) < 0.02
        assert np.abs(ca.actions - dp_data.actions).mean() < 0.01


def test_policy_iteration_converges(cfg, env):
    _, _, learner = pipeline.run_fqi_costs(cfg.with_k(0.005), env, eta=0.5, n_policy_iterations=20)
    assert learner.converged
    assert abs(learner.price_history[-1] - learner.price_history[-2]) < 1e-4


def test_turnover_falls_with_k(cfg, env):
    turns = [turnover(pipeline.run_fqi_costs(cfg.with_k(k), env, eta=0.5)[1].actions)
             for k in (0.0, 0.001, 0.005, 0.02)]
    assert all(a > b for a, b in zip(turns, turns[1:]))


def test_price_rises_with_k_without_drift(cfg):
    cfg0 = replace(cfg, market=replace(cfg.market, mu=cfg.market.r))
    env = pipeline.build_environment(cfg0)
    prices = [pipeline.run_fqi_costs(cfg0.with_k(k), env, eta=0.5)[1].price
              for k in (0.0, 0.001, 0.005, 0.02)]
    assert all(a < b for a, b in zip(prices, prices[1:]))


@pytest.mark.parametrize("kind,lam,k", [("quadratic", 0.001, 0.005), ("quadratic", 0.01, 0.02),
                                        ("proportional", 0.01, 0.005), ("proportional", 0.001, 0.002)])
def test_cost_aware_beats_cost_unaware_hedge(cfg, kind, lam, k):
    """Scored by the same evaluator, optimising for costs must beat ignoring them (mu = r, no drift)."""
    c = replace(cfg, costs=replace(cfg.costs, kind=kind, k=k), learner=replace(cfg.learner, risk_lambda=lam),
                market=replace(cfg.market, mu=cfg.market.r))
    env = pipeline.build_environment(c)
    dp_data, _ = pipeline.run_dp(c, env)
    _, ca, _ = pipeline.run_fqi_costs(c, env, eta=0.5)
    assert pipeline.evaluate_hedge(c, dp_data, ca.actions).price < pipeline.evaluate_hedge(c, dp_data, dp_data.actions).price


def test_evaluator_matches_dp_learner(cfg, env):
    dp_data, dp = pipeline.run_dp(cfg.with_k(0.002), env)
    assert abs(pipeline.evaluate_hedge(cfg.with_k(0.002), dp_data, dp_data.actions).price - dp.price) < 1e-9


def test_course_fqi_rejects_costs(cfg, env):
    with pytest.raises(ValueError, match="CostAwareFQILearner"):
        pipeline.run_fqi(cfg.with_k(0.001), env, eta=0.5)


# ---- proportional costs ---------------------------------------------------------------

from grid_reference import grid_reference_price  # noqa: E402

from qlbs.learners import CostAwareFQILearner, no_trade_fraction  # noqa: E402


def _proportional(cfg, lam=0.01, mu=None):
    out = replace(cfg, costs=replace(cfg.costs, kind="proportional"),
                  learner=replace(cfg.learner, risk_lambda=lam))
    return out if mu is None else replace(out, market=replace(out.market, mu=mu))


def test_transaction_costs_proportional():
    a = np.array([[-0.5, -0.3, 0.0]])
    S = np.array([[100.0, 110.0, 90.0]])
    c = transaction_costs(a, S, CostParams(kind="proportional", k=0.001))
    assert np.allclose(c, [[0.001 * 100 * 0.5, 0.001 * 110 * 0.2, 0.001 * 90 * 0.3]])


def test_policy_is_a_no_trade_band(cfg, env):
    """For each path a*(a_prev) = clip(a_prev, a_buy, a_sell): slope 1 inside the band, 0 outside."""
    c = _proportional(cfg).with_k(0.002)
    data = pipeline.dataset(c, env, 0.5)
    learner = CostAwareFQILearner(c.learner.risk_lambda)
    learner.fit(data)
    t = 2
    grid = np.linspace(-1.0, 0.2, 61)
    a = np.stack([learner.steps[t].evaluate(data.features[t], env.market.S[:, t], ap)[0] for ap in grid])
    slopes = np.diff(a, axis=0) / np.diff(grid)[:, None]
    # clip(a_prev, lo, hi) has slope in [0, 1] (exactly 0 or 1 except on intervals containing an edge)
    assert np.all((slopes > -1e-8) & (slopes < 1 + 1e-8))
    assert np.mean((np.abs(slopes) < 1e-8) | (np.abs(slopes - 1) < 1e-8)) > 0.9
    inside = np.abs(a - grid[:, None]) < 1e-12
    assert inside.any() and (~inside).any()                            # band exists and is finite


def test_no_trade_share_grows_with_k(cfg, env):
    shares = [no_trade_fraction(pipeline.run_fqi_costs(_proportional(cfg).with_k(k), env, 0.5)[1].actions)
              for k in (0.0, 0.0005, 0.002, 0.005)]
    assert shares[0] == 0.0
    assert all(a < b for a, b in zip(shares, shares[1:]))


def test_proportional_price_rises_with_k_without_drift(cfg):
    c = _proportional(cfg, mu=cfg.market.r)
    env = pipeline.build_environment(c)
    prices = [pipeline.run_fqi_costs(c.with_k(k), env, 0.5)[1].price for k in (0.0, 0.0005, 0.002, 0.005)]
    assert all(a < b for a, b in zip(prices, prices[1:]))


@pytest.mark.parametrize("k", [0.0005, 0.002])
def test_band_learner_matches_grid_reference(cfg, env, k):
    c = _proportional(cfg).with_k(k)
    data = pipeline.dataset(c, env, 0.5)
    band = CostAwareFQILearner(c.learner.risk_lambda, n_policy_iterations=1).fit(data).price
    ref = grid_reference_price(data, c.learner.risk_lambda)
    assert abs(band - ref) < 0.03
