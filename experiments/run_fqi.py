"""Off-policy Fitted Q-Iteration: learn the QLBS price from noisy hedges.

With costs.k = 0 this runs the course FQI and the cost-aware learner side by side.
With costs.k > 0 only the cost-aware learner applies.
"""

from _common import RESULTS, parse_args

from qlbs import pipeline
from qlbs.learners import no_trade_fraction, turnover
from qlbs.plotting import plot_action_comparison, plot_paths


def _extra(p):
    p.add_argument("--eta", type=float, default=None, help="override noise level from config")
    p.add_argument("--action-mode", choices=["dp", "argmax"], default="dp",
                   help="action rule of the frictionless course FQI")


def main() -> None:
    args, cfg = parse_args(__doc__, _extra)
    eta = cfg.learner.eta if args.eta is None else args.eta
    k, g = cfg.costs.k, cfg.market.gamma

    env = pipeline.build_environment(cfg)
    dp_data, dp_result = pipeline.run_dp(cfg, env)
    _, ca_result, ca = pipeline.run_fqi_costs(cfg, env, eta)

    print(f"eta = {eta}, k = {k} ({cfg.costs.kind}), mu = {cfg.market.mu}, lambda = {cfg.learner.risk_lambda}")
    if not cfg.costs.active:
        _, fqi_result = pipeline.run_fqi(cfg, env, eta, action_mode=args.action_mode)
        print(f"Course FQI price ({args.action_mode:6s}) : {fqi_result.price:.4f}")
    status = ("converged" if ca.converged else
              f"2-cycle, amplitude {ca.cycle_amplitude:.4f}" if ca.cycle_amplitude else "not converged")
    print(f"Cost-aware FQI price     : {ca_result.price:.4f}  "
          f"(turnover {turnover(ca_result.actions):.3f}, no-trade {no_trade_fraction(ca_result.actions):.0%}, "
          f"PV costs {ca_result.expected_cost(g):.4f}, {len(ca.price_history)} policy iterations, {status})")
    print(f"Cost-unaware DP hedge    : {dp_result.price:.4f}  "
          f"(turnover {turnover(dp_data.actions):.3f}, PV costs {dp_result.expected_cost(g):.4f})")
    print(f"Black-Scholes price      : {pipeline.black_scholes(cfg):.4f}")

    if not args.no_plots:
        tag = f"eta{int(round(100 * eta))}_k{k:g}"
        plot_paths(ca_result.q_star, "Optimal Q-function (cost-aware FQI)").savefig(
            RESULTS / f"fqi_q_star_{tag}.png", dpi=150)
        plot_action_comparison(dp_data.actions, ca_result.actions).savefig(
            RESULTS / f"fqi_actions_{tag}.png", dpi=150)


if __name__ == "__main__":
    main()
