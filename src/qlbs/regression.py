"""Shared ridge-regression helper used by every backward-recursion step."""

from __future__ import annotations

import numpy as np


def ridge_solve(gram: np.ndarray, rhs: np.ndarray, reg_param: float) -> np.ndarray:
    """Solve (gram + reg * I) w = rhs."""
    return np.linalg.solve(gram + reg_param * np.eye(gram.shape[0]), rhs)
