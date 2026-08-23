import numpy as np

from projects.random_walk_diffusion.random_walk import (
    estimate_diffusion_coefficient,
    simulate_random_walk_2d,
)


def test_random_walk_is_reproducible() -> None:
    first = simulate_random_walk_2d(
        n_walkers=100,
        n_steps=20,
        seed=123,
    )

    second = simulate_random_walk_2d(
        n_walkers=100,
        n_steps=20,
        seed=123,
    )

    np.testing.assert_allclose(
        first.mean_squared_displacement,
        second.mean_squared_displacement,
    )


def test_initial_msd_is_zero() -> None:
    result = simulate_random_walk_2d(
        n_walkers=100,
        n_steps=10,
        seed=123,
    )

    assert result.mean_squared_displacement[0] == 0.0


def test_msd_grows_with_simulation_time() -> None:
    result = simulate_random_walk_2d(
        n_walkers=5_000,
        n_steps=100,
        seed=123,
    )

    assert result.mean_squared_displacement[-1] > result.mean_squared_displacement[10]


def test_diffusion_coefficient_is_positive() -> None:
    result = simulate_random_walk_2d(
        n_walkers=5_000,
        n_steps=100,
        seed=123,
    )

    diffusion_coefficient = estimate_diffusion_coefficient(
        result.times,
        result.mean_squared_displacement,
    )

    assert diffusion_coefficient > 0.0