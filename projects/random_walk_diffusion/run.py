from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from stochastic_physics.random_walk import (
    estimate_diffusion_coefficient,
    simulate_random_walk_2d,
)


def main() -> None:
    n_walkers = 5_000
    n_steps = 500
    step_std = 1.0
    seed = 2026

    snapshot_steps = (0, 50, 100, 250, 500)

    result = simulate_random_walk_2d(
        n_walkers=n_walkers,
        n_steps=n_steps,
        step_std=step_std,
        seed=seed,
        snapshot_steps=snapshot_steps,
    )

    diffusion_coefficient = estimate_diffusion_coefficient(
        result.times,
        result.mean_squared_displacement,
    )

    theoretical_diffusion_coefficient = step_std**2 / 2.0

    relative_error = abs(
        diffusion_coefficient - theoretical_diffusion_coefficient
    ) / theoretical_diffusion_coefficient


    figure_dir = Path("figures/random_walk_diffusion")
    result_dir = Path("results/random_walk_diffusion")

    figure_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    output = np.column_stack(
        (
            result.times,
            result.mean_squared_displacement,
        )
    )

    np.savetxt(
        result_dir / "msd.csv",
        output,
        delimiter=",",
        header="step,mean_squared_displacement",
        comments="",
    )

    plt.figure(figsize=(7, 5))
    plt.plot(
        result.times,
        result.mean_squared_displacement,
        label="simulation",
    )

    theoretical_msd = (
        4.0 * theoretical_diffusion_coefficient * result.times
    )

    plt.plot(
        result.times,
        theoretical_msd,
        "--",
        label=r"theory: $\langle r^2\rangle = 4Dt$", 
    )

    plt.xlabel("step")
    plt.ylabel("mean squared displacement")
    plt.title("2D random walk: diffusive scaling")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        figure_dir / "msd_vs_time.png",
        dpi=180,
    )
    plt.close()

    plt.figure(figsize=(7, 6))

    display_steps = (50, 100, 250, 500)
    n_display = 800

    for step in display_steps:
        x, y = result.snapshots[step]

        plt.scatter(
            x[:n_display],
            y[:n_display],
            s=6,
            alpha=0.25,
            label=f"t = {step}",
        )

    plt.gca().set_aspect("equal", adjustable="box")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Spreading of independent random walkers")
    plt.legend(markerscale=3)
    plt.tight_layout()
    plt.savefig(
        figure_dir / "walker_spreading.png",
        dpi=180,
    )
    plt.close()

    print(f"Walkers: {n_walkers:,}")
    print(f"Steps:   {n_steps:,}")
    print(f"Estimated D:   {diffusion_coefficient:.6f}")
    print(f"Theoretical D: {theoretical_diffusion_coefficient:.6f}")
    print(f"Relative error: {100.0 * relative_error:.2f}%")    
    print()
    print(f"Results: {result_dir / 'msd.csv'}")
    print(f"Figures: {figure_dir}")


if __name__ == "__main__":
    main()