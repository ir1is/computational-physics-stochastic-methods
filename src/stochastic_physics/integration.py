from dataclasses import dataclass
from math import erf, exp, pi, sqrt
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class MonteCarloResult:
    estimate: float
    sample_std: float
    standard_error: float
    runtime_s: float
    n_samples: int


def integrand(x: np.ndarray) -> np.ndarray:
    """Target function f(x) = exp(-x^2)."""
    return np.exp(-(x**2))


def exact_integral() -> float:
    """Exact value of integral from 0 to 1 of exp(-x^2) dx."""
    return 0.5 * sqrt(pi) * erf(1.0)


def truncated_exponential_pdf(x: np.ndarray) -> np.ndarray:
    """Normalized proposal p(x) proportional to exp(-x) on [0, 1]."""
    normalization = 1.0 - exp(-1.0)
    return np.exp(-x) / normalization


def sample_truncated_exponential(
    rng: np.random.Generator,
    n_samples: int,
) -> np.ndarray:
    """Sample from the truncated exponential distribution using inverse CDF."""
    u = rng.random(n_samples)
    return -np.log1p(-u * (1.0 - exp(-1.0)))


def _summarize(
    values: np.ndarray,
    runtime_s: float,
) -> MonteCarloResult:
    n_samples = len(values)

    if n_samples < 2:
        raise ValueError("At least two Monte Carlo samples are required.")

    sample_std = float(np.std(values, ddof=1))

    return MonteCarloResult(
        estimate=float(np.mean(values)),
        sample_std=sample_std,
        standard_error=sample_std / sqrt(n_samples),
        runtime_s=runtime_s,
        n_samples=n_samples,
    )


def uniform_monte_carlo(
    n_samples: int,
    rng: np.random.Generator,
) -> MonteCarloResult:
    """Estimate the integral using uniform sampling on [0, 1]."""
    start = perf_counter()

    x = rng.random(n_samples)
    values = integrand(x)

    runtime = perf_counter() - start

    return _summarize(values, runtime)


def importance_monte_carlo(
    n_samples: int,
    rng: np.random.Generator,
) -> MonteCarloResult:
    """Estimate the integral using truncated-exponential importance sampling."""
    start = perf_counter()

    x = sample_truncated_exponential(rng, n_samples)
    proposal = truncated_exponential_pdf(x)
    weighted_values = integrand(x) / proposal

    runtime = perf_counter() - start

    return _summarize(weighted_values, runtime)
