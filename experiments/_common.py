"""Shared CLI plumbing for experiment scripts."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from qlbs.config import Config

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def parse_args(description: str, extra=None) -> tuple[argparse.Namespace, Config]:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=ROOT / "configs" / "default.yaml", type=Path)
    parser.add_argument("--k", type=float, default=None, help="override transaction-cost rate costs.k")
    parser.add_argument("--kind", choices=["quadratic", "proportional"], default=None,
                        help="override transaction-cost model costs.kind")
    parser.add_argument("--mu", type=float, default=None, help="override stock drift (mu = r removes drift effects)")
    parser.add_argument("--risk-lambda", type=float, default=None, help="override risk aversion learner.risk_lambda")
    parser.add_argument("--no-plots", action="store_true", help="skip saving figures")
    if extra:
        extra(parser)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    cfg = Config.from_yaml(args.config)
    if args.k is not None:
        cfg = cfg.with_k(args.k)
    if args.kind is not None:
        cfg = replace(cfg, costs=replace(cfg.costs, kind=args.kind))
    if args.mu is not None:
        cfg = replace(cfg, market=replace(cfg.market, mu=args.mu))
    if args.risk_lambda is not None:
        cfg = replace(cfg, learner=replace(cfg.learner, risk_lambda=args.risk_lambda))
    return args, cfg
