"""Sweep the off-policy noise level and record FQI price mean / std over repeats.

Replaces the hard-coded numbers in the original notebook with a reproducible run.
"""

import csv

import numpy as np
from _common import RESULTS, parse_args

from qlbs import pipeline
from qlbs.plotting import plot_noise_sweep


def _extra(p):
    p.add_argument("--etas", type=float, nargs="+", default=[0.15, 0.25, 0.35, 0.5])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--action-mode", choices=["dp", "argmax"], default="dp")


def main() -> None:
    args, cfg = parse_args(__doc__, _extra)
    env = pipeline.build_environment(cfg)
    _, dp_result = pipeline.run_dp(cfg, env)

    def price(eta, seed):
        if cfg.costs.active:   # course FQI cannot handle costs
            return pipeline.run_fqi_costs(cfg, env, eta, seed=seed)[1].price
        return pipeline.run_fqi(cfg, env, eta, seed=seed, action_mode=args.action_mode)[1].price

    rows = []
    for eta in args.etas:
        prices = [price(eta, cfg.seed + 100 + rep) for rep in range(args.repeats)]
        rows.append((eta, float(np.mean(prices)), float(np.std(prices))))
        print(f"eta={eta:.2f}  mean={rows[-1][1]:.4f}  std={rows[-1][2]:.4f}")

    print(f"on-policy DP price = {dp_result.price:.4f}, Black-Scholes = {pipeline.black_scholes(cfg):.4f}")

    with open(RESULTS / "noise_sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["eta", "mean_price", "std_price"])
        writer.writerows(rows)

    if not args.no_plots:
        etas, means, stds = zip(*rows)
        plot_noise_sweep(etas, means, stds, reference=dp_result.price).savefig(RESULTS / "noise_sweep.png", dpi=150)


if __name__ == "__main__":
    main()
