# Computational Physics - Stochastic Methods

A scientific-computing portfolio exploring stochastic and numerical methods in physics with Python.

The repository follows the complete workflow:

**physical problem -> mathematical model -> numerical method -> implementation -> validation -> uncertainty analysis -> performance analysis -> interpretation**

## Projects

| Project | Physics | Numerical method |
| --- | --- | --- |
| [Monte Carlo Integration and Variance Reduction](projects/monte_carlo_integration/) | Numerical integration, stochastic estimation | Uniform Monte Carlo, importance sampling, convergence analysis |
| [Random Walks and Diffusion](projects/random_walk_diffusion/) | Diffusion, stochastic processes | 2D random walks, mean squared displacement, diffusion coefficient |
| Radioactive Decay | Nuclear decay, stochastic processes | Monte Carlo simulation, analytical comparison |
| Classical Particle Simulation | Interacting particle systems, statistical mechanics | Metropolis sampling, Lennard-Jones potential, periodic boundaries |
| Variational Monte Carlo | Quantum mechanics, variational principle | Metropolis sampling, VMC, numerical quadrature |

## Monte Carlo Integration and Importance Sampling

The first completed module studies the integral

\[
I = \int_0^1 e^{-x^2}\,dx
\]

using uniform Monte Carlo integration and importance sampling with a truncated exponential proposal distribution.

The exact reference value is

\[
I = \frac{\sqrt{\pi}}{2}\operatorname{erf}(1)
\approx 0.7468241328.
\]

### Why importance sampling?

Uniform Monte Carlo samples all points in the integration interval equally.

Importance sampling instead draws samples from

\[
p(x) \propto e^{-x},
\]

placing more samples in regions that contribute strongly to the integral.

The estimator remains unbiased through the importance weight

\[
\hat I =
\frac{1}{N}
\sum_{i=1}^{N}
\frac{f(x_i)}{p(x_i)}.
\]

### Reproducible benchmark

Both methods were benchmarked over 30 random seeds for

\[
N = 10^3,\;10^4,\;10^5,\;10^6.
\]

For each configuration the benchmark records:

- estimator bias
- root-mean-square error (RMSE)
- empirical standard deviation
- estimated standard error
- median runtime
- runtime interquartile range

Explicit NumPy random generators and deterministic seeds make the numerical experiment reproducible. Wall-clock runtime is treated separately as a variable performance measurement.

### Main result

At comparable numerical accuracy:

| Method | Samples | RMSE | Median runtime |
| --- | ---: | ---: | ---: |
| Uniform Monte Carlo | 1,000,000 | 1.76e-4 | 0.0177 s |
| Importance sampling | 100,000 | 1.71e-4 | 0.00560 s |

Importance sampling therefore reaches approximately the same RMSE with:

- **10x fewer samples**
- **about 3.2x lower median runtime**

For equal sample counts, importance sampling also substantially reduces estimator variance.

The measured convergence is consistent with the expected Monte Carlo scaling

\[
\mathrm{RMSE} \propto N^{-1/2}.
\]

A log-log fit gives approximately:

- uniform Monte Carlo: \(N^{-0.46}\)
- importance sampling: \(N^{-0.50}\)

### Convergence

![Monte Carlo convergence](figures/importance_sampling/rmse_vs_samples.png)

### Accuracy versus computational cost

![Accuracy versus runtime](figures/importance_sampling/rmse_vs_runtime.png)

### Integrand and sampling density

![Integrand and sampling density](figures/importance_sampling/integrand_and_sampling_density.png)

## Scientific software structure

The numerical implementation is separated from experiment orchestration and analysis:

- `src/stochastic_physics/` - reusable numerical algorithms
- `projects/` - runnable computational-physics projects
- `tests/` - numerical and physical validation
- `results/` - reproducible benchmark data
- `figures/` - generated scientific visualizations
- `notebooks/` - scientific analysis and interpretation

The Monte Carlo module includes:

- explicit `numpy.random.Generator` usage
- deterministic seed management
- analytical reference values
- typed result objects
- estimator uncertainty
- automated numerical tests
- command-line experiment configuration
- reproducible CSV output
- runtime benchmarking
- GitHub Actions continuous integration

## Run locally

Create and activate a virtual environment, then install the project:

```bash
pip install -e ".[dev]"