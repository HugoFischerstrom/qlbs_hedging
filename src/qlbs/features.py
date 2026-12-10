"""B-spline basis functions Phi_n(X) used to expand hedges and Q-functions.

Uses scipy's BSpline instead of the unmaintained `bspline` package.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline


class BSplineBasis:
    """Clamped B-spline basis on [x_min, x_max] with uniformly spaced interior knots."""

    def __init__(self, n_basis: int = 12, degree: int = 3) -> None:
        if n_basis < degree + 1:
            raise ValueError("n_basis must be >= degree + 1")
        self.n_basis = n_basis
        self.degree = degree
        self.knots: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "BSplineBasis":
        lo, hi = float(np.min(X)), float(np.max(X))
        n_interior = self.n_basis - self.degree - 1
        interior = np.linspace(lo, hi, n_interior + 2)[1:-1]
        self.knots = np.concatenate(
            [np.full(self.degree + 1, lo), interior, np.full(self.degree + 1, hi)]
        )
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Evaluate all basis functions at points x (any shape) -> x.shape + (n_basis,)."""
        if self.knots is None:
            raise RuntimeError("call fit() before transform()")
        lo, hi = self.knots[0], self.knots[-1]
        flat = np.clip(np.asarray(x, dtype=float).ravel(), lo, hi)
        design = BSpline.design_matrix(flat, self.knots, self.degree).toarray()
        return design.reshape(*np.shape(x), self.n_basis)

    def feature_tensor(self, X: np.ndarray) -> np.ndarray:
        """Features for a (N, T+1) state array, returned as (T+1, N, n_basis)."""
        return np.moveaxis(self.transform(X), 1, 0)
