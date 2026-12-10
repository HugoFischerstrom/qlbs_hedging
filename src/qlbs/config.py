"""Typed configuration objects, loadable from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class MarketParams:
    S0: float = 100.0
    mu: float = 0.05
    sigma: float = 0.15
    r: float = 0.03
    maturity: float = 1.0
    n_steps: int = 6
    n_paths: int = 10_000

    @property
    def dt(self) -> float:
        return self.maturity / self.n_steps

    @property
    def gamma(self) -> float:
        """One-step discount factor exp(-r dt)."""
        return float(np.exp(-self.r * self.dt))


@dataclass(frozen=True)
class OptionParams:
    strike: float = 100.0
    kind: str = "put"

    def __post_init__(self) -> None:
        if self.kind not in ("put", "call"):
            raise ValueError(f"kind must be 'put' or 'call', got {self.kind!r}")


@dataclass(frozen=True)
class LearnerParams:
    risk_lambda: float = 0.001
    reg_param: float = 1e-3
    n_basis: int = 12
    spline_degree: int = 3
    eta: float = 0.5
    hedge_coef: float = 0.0


@dataclass(frozen=True)
class CostParams:
    """Transaction costs paid when the hedge changes from a_{t-1} to a_t.

    quadratic:    c_t = k * S_t * (a_t - a_{t-1})^2
    proportional: c_t = k * S_t * |a_t - a_{t-1}|   (k = 0.001 is 10 bp of notional traded)
    k = 0 switches costs off.
    """

    kind: str = "quadratic"
    k: float = 0.0
    unwind_at_maturity: bool = True   # pay to close the hedge (a_T = 0) at maturity

    def __post_init__(self) -> None:
        if self.kind not in ("quadratic", "proportional"):
            raise ValueError(f"kind must be 'quadratic' or 'proportional', got {self.kind!r}")
        if self.k < 0:
            raise ValueError("k must be >= 0")

    @property
    def active(self) -> bool:
        return self.k > 0


@dataclass(frozen=True)
class Config:
    market: MarketParams = field(default_factory=MarketParams)
    option: OptionParams = field(default_factory=OptionParams)
    learner: LearnerParams = field(default_factory=LearnerParams)
    costs: CostParams = field(default_factory=CostParams)
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(
            market=_build(MarketParams, raw.get("market", {})),
            option=_build(OptionParams, raw.get("option", {})),
            learner=_build(LearnerParams, raw.get("learner", {})),
            costs=_build(CostParams, raw.get("costs", {})),
            seed=int(raw.get("seed", 42)),
        )

    def with_k(self, k: float) -> "Config":
        """Copy of this config with a different transaction-cost rate."""
        return replace(self, costs=replace(self.costs, k=k))


def _build(dc, values: dict):
    known = {f.name for f in fields(dc)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys for {dc.__name__}: {sorted(unknown)}")
    return dc(**values)
