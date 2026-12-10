"""Brute-force reference for proportional costs: continuation values are kept on
a fixed action grid (no quadratic approximation) and the argmax is a grid search.
Uses the behaviour portfolio only, so compare with n_policy_iterations=1."""

import numpy as np


def grid_reference_price(data, risk_lambda, hedge_coef=0.0, reg_param=1e-3, G=61, lo=-1.2, hi=0.3):
    m, g, lam, k = data.market, data.gamma, risk_lambda, data.costs.k
    A = np.unique(np.append(np.linspace(lo, hi, G), 0.0))
    i0 = int(np.flatnonzero(A == 0.0)[0])
    N, T1 = data.Pi.shape
    rows = np.arange(N)

    base = -data.payoff - lam * data.Pi[:, -1].var()
    unwind = k if data.costs.unwind_at_maturity else 0.0
    J = Q = base[:, None] - unwind * m.S[:, -1][:, None] * np.abs(A)    # (N, G) over a_prev

    for t in range(T1 - 2, -1, -1):
        phi, S = data.features[t], m.S[:, t]
        dS, dSh, P = m.delta_S[:, t], m.delta_S_hat[:, t], data.Pi_hat[:, t + 1]
        Y = np.column_stack([-lam * g**2 * P**2, g * dS + 2 * lam * g**2 * P * dSh,
                             -2 * lam * g**2 * dSh**2, g * dS, g * J, g * Q])
        F = phi @ np.linalg.solve(phi.T @ phi + reg_param * np.eye(phi.shape[1]), phi.T @ Y)
        r0, r1, r2, drift = F[:, 0], F[:, 1], F[:, 2], F[:, 3]
        Gn = len(A)
        smooth_J = r0[:, None] + (r1 - (1 - hedge_coef) * drift)[:, None] * A + 0.5 * r2[:, None] * A**2 + F[:, 4:4 + Gn]
        smooth_Q = r0[:, None] + r1[:, None] * A + 0.5 * r2[:, None] * A**2 + F[:, 4 + Gn:]

        Jn, Qn = np.empty((N, Gn)), np.empty((N, Gn))
        for j in ([i0] if t == 0 else range(Gn)):
            cost = k * S[:, None] * np.abs(A - A[j])
            best = (smooth_J - cost).argmax(axis=1)
            Jn[:, j] = (smooth_J - cost)[rows, best]
            Qn[:, j] = (smooth_Q - cost)[rows, best]
        J, Q = Jn, Qn
    return float(-Q[:, i0].mean())
