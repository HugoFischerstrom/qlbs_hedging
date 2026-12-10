"""Vectorised option payoffs."""

from __future__ import annotations

import numpy as np

from .config import OptionParams


def put_payoff(S_T: np.ndarray, strike: float) -> np.ndarray:
    return np.maximum(strike - S_T, 0.0)


def call_payoff(S_T: np.ndarray, strike: float) -> np.ndarray:
    return np.maximum(S_T - strike, 0.0)


def terminal_payoff(S_T: np.ndarray, option: OptionParams) -> np.ndarray:
    fn = put_payoff if option.kind == "put" else call_payoff
    return fn(S_T, option.strike)
