# Monte Carlo Integration and Variance Reduction

Comparison of uniform Monte Carlo integration and importance sampling for

\[
I = \int_0^1 e^{-x^2}\,dx.
\]

## Files

- `integration.py` - numerical estimators and probability distributions
- `run.py` - single reproducible comparison
- `benchmark.py` - multi-seed convergence and runtime analysis
- `tests/` - numerical validation
- `results/` - benchmark data
- `figures/` - generated plots

## Run

```bash
python -m projects.monte_carlo_integration.run