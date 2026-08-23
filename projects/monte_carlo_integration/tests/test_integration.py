import numpy as np

from projects.monte_carlo_integration.integration import (
    exact_integral,
    importance_monte_carlo,
    sample_truncated_exponential,
    truncated_exponential_pdf,
    uniform_monte_carlo,
)


def test_exact_integral() -> None:
    assert np.isclose(
        exact_integral(),
        0.7468241328124271,
        atol=1e-14,
    )


def test_proposal_is_normalized() -> None:
    x = np.linspace(0.0, 1.0, 100_001)

    integral = np.trapezoid(
        truncated_exponential_pdf(x),
        x,
    )

    assert np.isclose(integral, 1.0, atol=1e-8)


def test_inverse_cdf_samples_stay_in_domain() -> None:
    rng = np.random.default_rng(123)

    x = sample_truncated_exponential(
        rng,
        100_000,
    )

    assert np.all(x >= 0.0)
    assert np.all(x <= 1.0)


def test_uniform_estimator_is_reasonable() -> None:
    rng = np.random.default_rng(123)

    result = uniform_monte_carlo(
        100_000,
        rng,
    )

    assert abs(result.estimate - exact_integral()) < 0.01


def test_importance_estimator_is_reasonable() -> None:
    rng = np.random.default_rng(123)

    result = importance_monte_carlo(
        100_000,
        rng,
    )

    assert abs(result.estimate - exact_integral()) < 0.01
