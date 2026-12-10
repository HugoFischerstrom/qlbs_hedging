"""Closed-form Black-Scholes benchmarks."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, r, sigma, tau):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    return d1, d1 - sigma * np.sqrt(tau)


def bs_put(S, K, r, sigma, tau):
    d1, d2 = _d1_d2(S, K, r, sigma, tau)
    return K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_call(S, K, r, sigma, tau):
    d1, d2 = _d1_d2(S, K, r, sigma, tau)
    return S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)


def bs_price(S, K, r, sigma, tau, kind: str = "put"):
    return bs_put(S, K, r, sigma, tau) if kind == "put" else bs_call(S, K, r, sigma, tau)
