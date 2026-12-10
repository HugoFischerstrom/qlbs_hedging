"""Sweep the transaction-cost rate k: price, turnover and costs of the
cost-aware FQI hedge vs the cost-unaware DP hedge.

Examples:
    python experiments/tc_sweep.py                                  # quadratic, config defaults
    python experiments/tc_sweep.py --mu 0.03                        # mu = r: no drift to harvest
    python experiments/tc_sweep.py --kind proportional --risk-lambda 0.01
"""

import csv

from _common import RESULTS, parse_args

from qlbs import pipeline
from qlbs.learners import no_trade_fraction, turnover
from qlbs.plotting import plot_tc_sweep

DEFAULT_KS = {
    "quadratic": [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05],
    "proportional": [0.0, 0.00025, 0.0005, 0.001, 0.002, 0.005, 0.01],   # 0.001 = 10 bp per unit traded
}


def _extra(p):
    p.add_argument("--ks", type=float, nargs="+", default=None)
    p.add_argument("--eta", type=float, default=None)


def main() -> None:
    args, base = parse_args(__doc__, _extra)
    eta = base.learner.eta if args.eta is None else args.eta
    ks = args.ks or DEFAULT_KS[base.costs.kind]
    env = pipeline.build_environment(base)
    g = base.market.gamma

    rows = []
    print(f"{base.costs.kind} costs, mu = {base.market.mu}, lambda = {base.learner.risk_lambda}, eta = {eta}, "
          f"Black-Scholes = {pipeline.black_scholes(base):.4f}")
    print("FQI price = learner's own -E[Q0]; eval = both hedges scored by the same course-QLBS evaluator")
    print(f"{'k':>8} {'FQI price':>10} {'FQI eval':>9} {'turnover':>9} {'no-trade':>9} {'PV cost':>8} | "
          f"{'DP eval':>9} {'turnover':>9} {'PV cost':>8}")
    for k in ks:
        cfg = base.with_k(k)
        dp_data, dp = pipeline.run_dp(cfg, env)
        _, ca, learner = pipeline.run_fqi_costs(cfg, env, eta)
        row = dict(k=k, fqi_price=ca.price, fqi_eval=pipeline.evaluate_hedge(cfg, dp_data, ca.actions).price,
                   fqi_turnover=turnover(ca.actions),
                   fqi_no_trade=no_trade_fraction(ca.actions), fqi_cost=ca.expected_cost(g),
                   fqi_cycle_amplitude=learner.cycle_amplitude,
                   dp_price=dp.price, dp_turnover=turnover(dp_data.actions), dp_cost=dp.expected_cost(g))
        rows.append(row)
        flag = f"  (2-cycle ±{row['fqi_cycle_amplitude']:.4f})" if row["fqi_cycle_amplitude"] else ""
        print(f"{k:>8g} {row['fqi_price']:>10.4f} {row['fqi_eval']:>9.4f} {row['fqi_turnover']:>9.3f} {row['fqi_no_trade']:>9.0%} "
              f"{row['fqi_cost']:>8.4f} | {row['dp_price']:>9.4f} {row['dp_turnover']:>9.3f} {row['dp_cost']:>8.4f}{flag}")

    tag = f"{base.costs.kind}_mu{base.market.mu:g}_lam{base.learner.risk_lambda:g}"
    with open(RESULTS / f"tc_sweep_{tag}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if not args.no_plots:
        title = (f"{base.costs.kind.capitalize()} costs (mu = {base.market.mu:g}, "
                 f"lambda = {base.learner.risk_lambda:g}, eta = {eta:g})")
        plot_tc_sweep(rows, title=title).savefig(RESULTS / f"tc_sweep_{tag}.png", dpi=150)


if __name__ == "__main__":
    main()
