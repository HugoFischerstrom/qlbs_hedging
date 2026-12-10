# Notebooks

- [`qlbs_walkthrough.ipynb`](qlbs_walkthrough.ipynb): the whole pipeline step by step (market
  simulation, basis functions, optimal hedge, DP, off-policy FQI, transaction costs). Each step is
  implemented from scratch in NumPy and checked against the `qlbs` function, with plots. It runs
  in about 45 seconds.

Notebooks import from the `qlbs` package (`pip install -e .` from the repo root, or they fall back
to `src/`) rather than redefining algorithms, so they hold only explanation and plots.
