"""Plotting helpers. Each function returns the Figure so callers decide to show or save."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_paths(values: np.ndarray, title: str, n_paths: int = 10, ax=None):
    """Plot a spread of sample paths from a (N, T+1) array."""
    ax = ax or plt.figure().gca()
    idx = np.linspace(0, values.shape[0] - 1, n_paths, dtype=int)
    ax.plot(values[idx].T)
    ax.set_xlabel("Time step")
    ax.set_title(title)
    return ax.figure


def plot_action_comparison(a_dp: np.ndarray, a_rl: np.ndarray, path: int = 0):
    fig, ax = plt.subplots()
    ax.plot(a_dp[path], label="DP action")
    ax.plot(a_rl[path], "--", label="RL action")
    ax.set_xlabel("Time step")
    ax.set_title(f"Optimal hedge, path {path}")
    ax.legend()
    return fig


def plot_tc_sweep(rows: list[dict], title: str = "Transaction-cost sweep"):
    """Price and turnover vs k for the cost-aware FQI hedge and the cost-unaware DP hedge."""
    ks = [r["k"] for r in rows]
    fig, (ax_p, ax_t) = plt.subplots(2, 1, sharex=True, figsize=(6, 6))
    ax_p.plot(ks, [r.get("fqi_eval", r["fqi_price"]) for r in rows], marker="o", label="Cost-aware FQI")
    ax_p.plot(ks, [r["dp_price"] for r in rows], marker="s", ls="--", label="Cost-unaware DP hedge")
    ax_p.set_ylabel("QLBS price (common evaluator)")
    ax_p.legend()
    ax_t.plot(ks, [r["fqi_turnover"] for r in rows], marker="o", label="Cost-aware FQI")
    ax_t.plot(ks, [r["dp_turnover"] for r in rows], marker="s", ls="--", label="Cost-unaware DP hedge")
    ax_t.set_ylabel("Turnover  E[Σ|Δa|]")
    ax_t.set_xlabel("Transaction-cost rate k")
    ax_t.set_xscale("symlog", linthresh=ks[1] if len(ks) > 1 and ks[0] == 0 else 1e-4)
    fig.suptitle(title)
    return fig


def plot_noise_sweep(etas, means, stds, reference: float | None = None, label: str = "QLBS price"):
    fig, (ax_mean, ax_std) = plt.subplots(2, 1, sharex=True, figsize=(6, 6))
    ax_mean.errorbar(etas, means, yerr=stds, marker="o", capsize=3, label=label)
    if reference is not None:
        ax_mean.axhline(reference, color="tab:red", lw=1.5, label="On-policy / benchmark")
    ax_mean.set_ylabel("Mean price")
    ax_mean.legend()
    ax_std.plot(etas, stds, marker="o")
    ax_std.set_ylabel("Std of price")
    ax_std.set_xlabel("Noise level eta")
    fig.suptitle("Option price vs action noise")
    return fig
