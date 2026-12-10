"""Cost-aware Fitted Q-Iteration with a stable argmax.

Why plain argmax FQI fails (see FQILearner(action_mode="argmax")):
  * the course reward penalises risk with the cross-sectional Var[Pi_t], a
    constant per date, so Q has no real curvature in a and -U1/U2 often picks
    a minimum;
  * even with a per-path risk term the true curvature (~ -2 lambda gamma^2
    E[dS_hat^2]) is tiny relative to the noise in Bellman targets, so it cannot
    be recovered by regressing on [1, a, a^2/2] x Phi(X).

What this learner does instead:
  The hedger knows its own reward. Its dependence on the action is analytic:

      R_t = gamma a dS_t - lambda gamma^2 (Pi_hat_{t+1} - a dS_hat_t)^2
            - k S_t (a - a_prev)^2

  (quadratic costs; proportional costs use k S |a - a_prev|), and a_t affects
  the future only as the next date's previous position a_prev. Q*_{t+1}(X',
  a_prev) is fitted per path as a quadratic in a_prev on a grid of held
  positions (exact for quadratic costs, a close approximation for proportional
  ones; checked against a brute-force grid solution), and only the conditional
  expectations of those coefficients given X_t are learned by regression on
  Phi(X_t). The argmax is closed-form: a single point for quadratic costs, a
  no-trade band [a_buy, a_sell] for proportional costs.

  Two values are tracked:
    J - the hedger's objective (risk + costs; drift only if hedge_coef = 1),
        which the policy maximises;
    Q - the actual QLBS reward under that policy, whose -E[Q_0] is the price.
  For hedge_coef = 1 they coincide. With hedge_coef = 0 and k = 0 the policy
  reproduces the pure risk-minimising DP hedge.

  The risk term needs Pi_hat_{t+1} of the policy being learned. Iteration 1
  uses the observed (behaviour) portfolio from the data; later iterations roll
  the learned policy forward on the same paths and recompute Pi (policy
  iteration). n_policy_iterations = 1 keeps it purely off-policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data import Dataset
from ..portfolio import previous_actions, rollback_portfolio, transaction_costs
from .base import QResult

_TARGETS = ("r0", "r1", "r2", "r2_raw", "drift", "J0", "J1", "J2", "Q0", "Q1", "Q2")


@dataclass
class _Step:
    """Regression weights at one date; Q_t(x, a_prev, a) is evaluated from them.

    Without costs, J and Q are quadratics in a:  j0 + j1 a + j2 a^2 / 2.
      quadratic costs:    subtract k S (a - a_prev)^2, still quadratic -> closed-form argmax
      proportional costs: subtract k S |a - a_prev|, concave with a kink at a_prev ->
                          no-trade band, a* = clip(a_prev, a_buy, a_sell) where
                          a_buy  = argmax j(a) - k S a   (buy up to here)
                          a_sell = argmax j(a) + k S a   (sell down to here)
    """

    weights: dict[str, np.ndarray]
    k: float
    kind: str
    hedge_coef: float
    bounds: tuple[float, float] = (-np.inf, np.inf)

    def evaluate(self, phi: np.ndarray, S: np.ndarray, a_prev):
        e = {name: phi @ w for name, w in self.weights.items()}
        kS = self.k * S
        cost_curv = -2 * kS if self.kind == "quadratic" else 0.0
        # risk curvature, floored at half the frictionless one so the sensitivity
        # correction can never flatten the objective and send a* to infinity
        risk_curv = np.minimum(e["r2"], 0.5 * e["r2_raw"])
        known_curv = np.minimum(risk_curv + cost_curv, -1e-10)    # reward (+ cost) curvature, < 0
        j2 = np.minimum(known_curv + e["J2"], 0.5 * known_curv)    # keep J strictly concave
        q2 = known_curv + e["Q2"]
        j1 = e["r1"] - (1 - self.hedge_coef) * e["drift"] + e["J1"]
        q1 = e["r1"] + e["Q1"]
        j0, q0 = e["r0"] + e["J0"], e["r0"] + e["Q0"]

        if self.kind == "quadratic":
            # j2, q2 already contain the -2kS curvature; add the a_prev terms
            j1, q1 = j1 + 2 * kS * a_prev, q1 + 2 * kS * a_prev
            j0, q0 = j0 - kS * a_prev**2, q0 - kS * a_prev**2
            a = np.clip(-j1 / j2, *self.bounds)
            cost = 0.0
        else:
            a_buy, a_sell = -(j1 - kS) / j2, -(j1 + kS) / j2      # a_buy <= a_sell since j2 < 0
            lo, hi = self.bounds
            a = np.clip(np.clip(a_prev, a_buy, a_sell), lo, hi)
            cost = kS * np.abs(a - a_prev)

        J = j0 + a * j1 + 0.5 * a**2 * j2 - cost
        Q = q0 + a * q1 + 0.5 * a**2 * q2 - cost
        return a, J, Q


class _QuadraticFit:
    """Least-squares fit of f(a_prev) ~ A + B a_prev + C a_prev^2 / 2 on a grid of positions.

    Exact when f is quadratic (quadratic costs). With proportional costs f is
    concave piecewise linear-quadratic, and the conditional expectation taken by
    the next regression smooths its kinks.
    """

    def __init__(self, grid: np.ndarray) -> None:
        self.grid = grid
        design = np.column_stack([np.ones_like(grid), grid, 0.5 * grid**2])
        self.pinv = np.linalg.pinv(design)          # (3, G)

    def __call__(self, fn):
        values = np.stack([fn(g) for g in self.grid])   # (G, N)
        A, B, C = self.pinv @ values
        return A, B, C


@dataclass
class CostAwareFQILearner:
    risk_lambda: float
    reg_param: float = 1e-3
    hedge_coef: float = 0.0
    n_policy_iterations: int = 30
    tol: float = 1e-4
    damping: float = 0.5   # Pi_next = (1 - damping) Pi_old + damping Pi_policy
    n_grid: int = 21
    bound_margin: float = 0.5   # actions are kept within the behaviour range +/- 50% of its span
    price_history: list[float] = field(default_factory=list, init=False)
    converged: bool = field(default=False, init=False)
    cycle_amplitude: float = field(default=0.0, init=False)
    steps: list[_Step] = field(default_factory=list, init=False, repr=False)

    def fit(self, data: Dataset) -> QResult:
        """Learn the policy; stops on convergence or on a detected 2-cycle.

        A 2-cycle happens with proportional costs when hedging is almost exactly
        worth its cost: the unhedged portfolio is risky enough to make hedging
        pay, the hedged one is not, and the band edges flip between iterations.
        `cycle_amplitude` records the price gap between the two policies.
        """
        Pi = data.Pi
        policy_actions = None
        sens = np.zeros((data.market.n_paths, data.market.n_steps))
        p = self.price_history = []
        self.converged, self.cycle_amplitude = False, 0.0
        result = None
        for it in range(self.n_policy_iterations):
            self.steps = self._backward(data, Pi, policy_actions, sens)
            result, Pi_policy = self._rollout(data)
            sens_policy = self._sensitivity(data, result.actions, Pi_policy) if data.costs.active else sens
            # first update replaces the behaviour portfolio outright, later ones are damped
            if it == 0:
                Pi, sens = Pi_policy, sens_policy
            else:
                Pi = (1 - self.damping) * Pi + self.damping * Pi_policy
                sens = (1 - self.damping) * sens + self.damping * sens_policy
            policy_actions = result.actions
            p.append(result.price)
            if len(p) > 1 and abs(p[-1] - p[-2]) < self.tol:
                self.converged = True
                break
            if len(p) > 3 and abs(p[-1] - p[-3]) < self.tol and abs(p[-2] - p[-4]) < self.tol:
                self.cycle_amplitude = abs(p[-1] - p[-2])
                break
        return result

    def _action_bounds(self, data: Dataset) -> tuple[float, float]:
        """Plausible hedge range: behaviour positions (and 0) widened by `bound_margin` of their span."""
        a = data.actions[:, :-1]
        lo, hi = min(a.min(), 0.0), max(a.max(), 0.0)
        pad = self.bound_margin * (hi - lo)
        return lo - pad, hi + pad

    def _position_grid(self, positions: list[np.ndarray]) -> _QuadraticFit:
        """Grid of previous positions to fit continuation values on: quantiles of the
        positions actually held (behaviour data and current policy), plus 0."""
        pool = np.concatenate(positions)
        qs = np.quantile(pool, np.linspace(0.02, 0.98, self.n_grid))
        return _QuadraticFit(np.unique(np.append(qs, 0.0)))

    # -- backward pass: fit weights for every date -------------------------------------
    def _backward(self, data: Dataset, Pi: np.ndarray, policy_actions: np.ndarray | None,
                  sens: np.ndarray) -> list[_Step]:
        """sens[:, t] = dPi_{t+1}/da_t under the current policy (0 without costs).

        The risk term Var_t[Pi_t] ~ gamma^2 (Pi_hat_{t+1}(a) - a dS_hat_t)^2 depends on
        a_t also through Pi_{t+1}: with costs, future hedges and costs depend on a_t
        (inside a no-trade band, a_t simply persists). Linearising
        Pi_hat_{t+1}(a) ~ Pi_hat_{t+1} + s (a - a_policy) keeps it quadratic in a:
        (P_eff - a dS_eff)^2 with dS_eff = dS_hat - s, P_eff = Pi_hat_{t+1} - s a_policy.
        """
        m, g, lam = data.market, data.gamma, self.risk_lambda
        k, kind = data.costs.k, data.costs.kind
        N, T1 = Pi.shape
        Pi_hat = Pi - Pi.mean(axis=0, keepdims=True)
        s_hat = sens - sens.mean(axis=0, keepdims=True)   # risk counts deviations, as for dS_hat
        bounds = self._action_bounds(data)
        a_pol = policy_actions if policy_actions is not None else np.zeros((N, T1))

        def held(t):   # positions held after trading at date t
            return [data.actions[:, t]] + ([policy_actions[:, t]] if policy_actions is not None else [])

        # terminal value in a_prev = a_{T-1}: -payoff - lam Var - unwind cost
        base = -data.payoff - lam * Pi[:, -1].var()
        S_T = m.S[:, -1]
        unwind = k if data.costs.unwind_at_maturity else 0.0
        if kind == "quadratic":
            terminal = lambda ap: base - unwind * S_T * ap**2
        else:
            terminal = lambda ap: base - unwind * S_T * np.abs(ap)
        nxt_J = nxt_Q = self._position_grid(held(T1 - 2))(terminal)

        steps: list[_Step | None] = [None] * (T1 - 1)
        for t in range(T1 - 2, -1, -1):
            phi, S = data.features[t], m.S[:, t]
            dS = m.delta_S[:, t]
            dSh = m.delta_S_hat[:, t] - s_hat[:, t]
            P = Pi_hat[:, t + 1] - s_hat[:, t] * a_pol[:, t]
            targets = np.column_stack([
                -lam * g**2 * P**2,
                g * dS + 2 * lam * g**2 * P * dSh,
                -2 * lam * g**2 * dSh**2,
                -2 * lam * g**2 * m.delta_S_hat[:, t]**2,
                g * dS,
                *(g * c for c in nxt_J),
                *(g * c for c in nxt_Q),
            ])
            gram = phi.T @ phi + self.reg_param * np.eye(phi.shape[1])
            W = np.linalg.solve(gram, phi.T @ targets)
            step = _Step(dict(zip(_TARGETS, W.T)), k, kind, self.hedge_coef, bounds)
            steps[t] = step

            if t > 0:   # continuation as a function of a_prev = a_{t-1}
                fit = self._position_grid(held(t - 1))
                nxt_J = fit(lambda ap: step.evaluate(phi, S, ap)[1])
                nxt_Q = fit(lambda ap: step.evaluate(phi, S, ap)[2])
        return steps

    # -- forward pass: run the learned policy on the data paths ------------------------
    def _rollout(self, data: Dataset) -> tuple[QResult, np.ndarray]:
        m, lam = data.market, self.risk_lambda
        N, T1 = data.Pi.shape
        actions = np.zeros((N, T1))
        q_star = np.empty((N, T1))
        a_prev = np.zeros(N)
        for t, step in enumerate(self.steps):
            actions[:, t], _, q_star[:, t] = step.evaluate(data.features[t], m.S[:, t], a_prev)
            a_prev = actions[:, t]

        cost = transaction_costs(actions, m.S, data.costs)
        Pi = rollback_portfolio(actions, data.payoff, m.delta_S, data.gamma, cost)
        q_star[:, -1] = -Pi[:, -1] - lam * Pi[:, -1].var()
        return QResult(q_star=q_star, actions=actions, cost=cost), Pi

    def _sensitivity(self, data: Dataset, actions: np.ndarray, Pi: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        """dPi_{t+1}/da_t per path by finite differences: bump a_t, re-run the policy from t+1."""
        m = data.market
        N, T1 = actions.shape
        sens = np.zeros((N, T1 - 1))
        for t in range(T1 - 1):
            bumped = actions.copy()
            ap = bumped[:, t] = actions[:, t] + eps
            for u in range(t + 1, T1 - 1):
                ap = bumped[:, u] = self.steps[u].evaluate(data.features[u], m.S[:, u], ap)[0]
            cost = transaction_costs(bumped, m.S, data.costs)
            Pi_b = rollback_portfolio(bumped, data.payoff, m.delta_S, data.gamma, cost)
            sens[:, t] = (Pi_b[:, t + 1] - Pi[:, t + 1]) / eps
        return sens


def turnover(actions: np.ndarray) -> float:
    """Mean total absolute trading per path, sum_t |a_t - a_{t-1}| (incl. unwind)."""
    return float(np.abs(actions - previous_actions(actions)).sum(axis=1).mean())


def no_trade_fraction(actions: np.ndarray, atol: float = 1e-10) -> float:
    """Share of rebalancing dates t = 1..T-1 at which the hedge is left unchanged."""
    da = actions[:, 1:-1] - actions[:, :-2]
    return float(np.mean(np.abs(da) <= atol))
