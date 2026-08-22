from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RandomWalkResult:
    times: np.ndarray
    mean_squared_displacement: np.ndarray
    final_x: np.ndarray
    final_y: np.ndarray
    snapshots: dict[int, tuple[np.ndarray, np.ndarray]]


def simulate_random_walk_2d(
    *,
    n_walkers: int,
    n_steps: int,
    step_std: float = 1.0,
    seed: int = 2026,
    snapshot_steps: tuple[int, ...] = (),
) -> RandomWalkResult:
    """Simulate independent unbiased random walkers in two dimensions."""

    if n_walkers <= 0:
        raise ValueError("n_walkers must be positive.")

    if n_steps <= 0:
        raise ValueError("n_steps must be positive.")

    if step_std <= 0:
        raise ValueError("step_std must be positive.")

    rng = np.random.default_rng(seed)

    x = np.zeros(n_walkers, dtype=float)
    y = np.zeros(n_walkers, dtype=float)

    x0 = x.copy()
    y0 = y.copy()

    times = np.arange(n_steps + 1)
    msd = np.zeros(n_steps + 1)

    requested_snapshots = set(snapshot_steps)
    snapshots: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    if 0 in requested_snapshots:
        snapshots[0] = (x.copy(), y.copy())

    for step in range(1, n_steps + 1):
        x += rng.normal(0.0, step_std, size=n_walkers)
        y += rng.normal(0.0, step_std, size=n_walkers)

        displacement_squared = (x - x0) ** 2 + (y - y0) ** 2
        msd[step] = float(np.mean(displacement_squared))

        if step in requested_snapshots:
            snapshots[step] = (x.copy(), y.copy())

    return RandomWalkResult(
        times=times,
        mean_squared_displacement=msd,
        final_x=x,
        final_y=y,
        snapshots=snapshots,
    )


def estimate_diffusion_coefficient(
    times: np.ndarray,
    mean_squared_displacement: np.ndarray,
) -> float:
    """Estimate D from the 2D relation MSD = 4 D t."""

    if len(times) != len(mean_squared_displacement):
        raise ValueError("times and MSD must have equal length.")

    if len(times) < 2:
        raise ValueError("At least two time points are required.")

    slope, _ = np.polyfit(times, mean_squared_displacement, deg=1)

    return float(slope / 4.0)