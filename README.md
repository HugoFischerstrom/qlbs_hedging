# QLBS Hedging

Pricing and hedging a European option with **reinforcement learning**, using the
QLBS model (*Q-Learner in the Black-Scholes(-Merton) world*, I. Halperin).

The project implements two solvers for the same Bellman equation:

| Solver | Data it needs | Module |
|---|---|---|
| **Dynamic programming** | On-policy: the optimal hedges | `qlbs.learners.dp` |
| **Fitted Q-Iteration** | Off-policy: noisy, sub-optimal hedges only | `qlbs.learners.fqi` |

Fitted Q-Iteration learns the option price from batch data in a model-free way:
it never sees the optimal policy, only `(X_t, a_t, R_t, X_{t+1})` transitions.

## Results (default config)

| | Put price (S₀ = K = 100, σ = 15%, T = 1y, 6 rebalances) |
|---|---|
| Black-Scholes | 4.530 |
| QLBS, DP (on-policy) | 4.684 |
| QLBS, FQI (η = 0.5 action noise) | 4.724 |

QLBS sits above Black-Scholes because it charges for the hedging risk left by
discrete rebalancing (risk aversion λ = 0.001). Across action-noise levels
η ∈ [0.15, 0.5], the FQI price stays within ~0.01 of the on-policy value
(`experiments/noise_sweep.py`).

## Transaction costs

Set the cost model and rate in [`configs/default.yaml`](configs/default.yaml):

```yaml
costs:
  kind: quadratic          # quadratic:    c_t = k * S_t * (a_t - a_{t-1})^2
                           # proportional: c_t = k * S_t * |a_t - a_{t-1}|  (k = 0.001 is 10 bp)
  k: 0.0                   # 0 = frictionless (default)
  unwind_at_maturity: true # pay to close the hedge at T
```

or override per run: `python experiments/run_fqi.py --kind proportional --k 0.002 --risk-lambda 0.01`.

Costs make the problem path-dependent: the state becomes `(X_t, a_{t-1})`.
`CostAwareFQILearner` ([learners/fqi_costs.py](src/qlbs/learners/fqi_costs.py)) handles this with a
**stable closed-form argmax**:

- The hedger's reward is known in closed form in the action, so only conditional
  expectations given `X_t` are learned by regression on Φ(X_t).
- `a_t` affects the future only as the next date's previous position. The continuation
  value is fitted per path as a quadratic in that position, on a grid of positions
  actually held. This is exact for quadratic costs, and for proportional costs it is
  checked against a brute-force grid solution ([tests/grid_reference.py](tests/grid_reference.py)).
- Quadratic costs give a single closed-form hedge. Proportional costs give a **no-trade
  band**: `a* = clip(a_prev, a_buy, a_sell)`, with both band edges in closed form.
- The policy maximises the hedger's objective J (risk + costs, plus drift only if
  `hedge_coef = 1`). The price is −E[Q₀] of the actual QLBS reward under that policy.
- Policy iteration (damped) replaces the behaviour portfolio with the learned policy's.
  It also estimates `∂Π_{t+1}/∂a_t`: with costs, today's hedge persists into the future
  (fully, inside the band), so it affects future risk, not just today's. Without this
  correction the learner under-hedged and lost to the cost-unaware hedge at higher λ.

At k = 0 it reproduces the DP hedge and price, at any noise level.

### Results (`experiments/tc_sweep.py`, η = 0.5)

Each learner's own price uses its own risk measure, so hedges are compared with
`pipeline.evaluate_hedge`, which scores any action array with the same course-QLBS evaluator.

**Proportional costs, λ = 0.01, μ = r** (`--kind proportional --risk-lambda 0.01 --mu 0.03`)

| k | cost-aware price | turnover | no-trade dates | cost-unaware DP hedge |
|---|---|---|---|---|
| 0 | 6.288 | 1.51 | 0% | 6.289 |
| 0.0005 | 6.373 | 1.23 | 23% | 6.369 |
| 0.002 | 6.598 | 0.95 | 45% | 6.609 |
| 0.005 | 6.947 | 0.71 | 59% | 7.091 |
| 0.01 | 7.367 | 0.49 | 71% | 7.899 |

**Quadratic costs, λ = 0.001** (default config; μ = r in brackets)

| k | cost-aware price | turnover | cost-unaware DP hedge |
|---|---|---|---|
| 0 | 4.685 (4.717) | 1.44 | 4.684 (4.717) |
| 0.001 | 4.479 (4.757) | 0.75 | 4.741 (4.779) |
| 0.005 | 4.305 (4.816) | 0.39 | 4.971 (5.025) |
| 0.02 | 4.179 (4.865) | 0.15 | 5.836 (5.953) |

- **The no-trade band widens with k** and turnover falls. Once costs matter, ignoring
  them is much more expensive (k = 0.01 proportional: 7.90 vs 7.37).
- **With μ = 5% the price falls with k.** A put hedge is short stock, which loses the
  excess drift μ − r. Costs make the hedger hold less of it, and with small λ the
  saved drift outweighs the added risk. With μ = r the price rises with k, as expected.
- **Small λ with proportional costs**: at λ = 0.001 and k ≥ 0.001 the hedger stops
  hedging almost entirely, because each unit traded costs more than the risk it removes.
  Near that point hedging is almost exactly worth its cost, so policy iteration can flip
  between two policies. The learner detects this and reports `cycle_amplitude`
  (≤ 0.01 in price).

**Caveats.**
- At very small proportional costs (k ≤ 0.001, λ = 0.01) the cost-aware hedge is
  marginally worse than ignoring costs (by ≤ 0.005): the approximation error is about
  the size of the possible savings.
- Behaviour actions enter only through the observed portfolio in the first policy
  iteration. This is semi-model-free: the dynamics are learned from samples, the reward
  structure is used analytically.

## Layout

```
src/qlbs/
  config.py       typed parameters, loaded from configs/*.yaml
  market.py       GBM simulation, state variable X_t, ΔS_t
  features.py     B-spline basis Φ(X) (scipy)
  hedging.py      risk-minimising hedge regression (A_t, B_t)
  portfolio.py    portfolio rollback and rewards
  data.py         on-/off-policy transition datasets
  learners/       dp.py, fqi.py, fqi_costs.py: one file per algorithm
  benchmarks.py   Black-Scholes closed forms
  pipeline.py     wiring used by the experiment scripts
  plotting.py
experiments/      runnable scripts; write figures/CSVs to results/
tests/            pytest suite
notebooks/        qlbs_walkthrough.ipynb: step-by-step walkthrough of the whole pipeline
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest
jupyter notebook notebooks/qlbs_walkthrough.ipynb   # guided tour
python experiments/run_dp.py
python experiments/run_fqi.py --eta 0.5
python experiments/run_fqi.py --action-mode argmax   # use the learned Q's own maximiser
python experiments/noise_sweep.py --repeats 5
python experiments/tc_sweep.py --mu 0.03          # quadratic-cost sweep
python experiments/tc_sweep.py --kind proportional --risk-lambda 0.01   # no-trade band
```

## Notes

- `FQILearner(action_mode="dp")` (the default, course version) evaluates the learned Q
  at the regression hedge. `action_mode="argmax"` uses `−U₁/U₂` and overprices
  (≈ 5.5 at η = 0.5). The course reward penalises risk with the cross-sectional
  `Var[Π_t]`, a constant per date, so the fitted Q has no real curvature in a
  (U₂ > 0 on up to 85% of paths) and the "argmax" is often a minimum.
  `CostAwareFQILearner` fixes this.
- `hedge_coef = 0` gives a pure risk-minimising hedge. Set it to 1 to add the
  `1/(2γλ)` drift term from the paper.
