"""On-policy DP solution: QLBS price vs Black-Scholes."""

from _common import RESULTS, parse_args

from qlbs import pipeline
from qlbs.plotting import plot_paths


def main() -> None:
    args, cfg = parse_args(__doc__)
    env = pipeline.build_environment(cfg)
    data, result = pipeline.run_dp(cfg, env)

    print(f"QLBS DP {cfg.option.kind} price : {result.price:.4f}")
    print(f"Black-Scholes price     : {pipeline.black_scholes(cfg):.4f}")

    if not args.no_plots:
        plot_paths(env.market.S, "Stock price paths").savefig(RESULTS / "dp_stock_paths.png", dpi=150)
        plot_paths(data.actions, "Optimal hedge (DP)").savefig(RESULTS / "dp_hedges.png", dpi=150)
        plot_paths(data.Pi, "Portfolio value").savefig(RESULTS / "dp_portfolio.png", dpi=150)


if __name__ == "__main__":
    main()
