import argparse
import csv
from pathlib import Path

import numpy as np

from projects.monte_carlo_integration.integration import (
    exact_integral,
    importance_monte_carlo,
    uniform_monte_carlo,
)

PROJECT_DIR = Path(__file__).resolve().parent

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare uniform Monte Carlo integration with importance sampling."
    )

    parser.add_argument(
        "--n-uniform",
        type=int,
        default=5_000_000,
    )

    parser.add_argument(
        "--n-importance",
        type=int,
        default=400_000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "results" / "importance_sampling_single_run.csv",    )

    args = parser.parse_args()

    seed_sequence = np.random.SeedSequence(args.seed)
    uniform_seed, importance_seed = seed_sequence.spawn(2)

    rng_uniform = np.random.default_rng(uniform_seed)
    rng_importance = np.random.default_rng(importance_seed)

    uniform = uniform_monte_carlo(
        args.n_uniform,
        rng_uniform,
    )

    importance = importance_monte_carlo(
        args.n_importance,
        rng_importance,
    )

    exact = exact_integral()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "method": "uniform",
            "N": uniform.n_samples,
            "estimate": uniform.estimate,
            "sample_std": uniform.sample_std,
            "standard_error": uniform.standard_error,
            "absolute_error": abs(uniform.estimate - exact),
            "runtime_s": uniform.runtime_s,
        },
        {
            "method": "importance",
            "N": importance.n_samples,
            "estimate": importance.estimate,
            "sample_std": importance.sample_std,
            "standard_error": importance.standard_error,
            "absolute_error": abs(importance.estimate - exact),
            "runtime_s": importance.runtime_s,
        },
    ]

    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    variance_reduction = uniform.sample_std**2 / importance.sample_std**2
    sample_reduction = uniform.n_samples / importance.n_samples
    speedup = uniform.runtime_s / importance.runtime_s

    print(f"Exact integral: {exact:.10f}")
    print()

    print(
        f"{'method':<14}"
        f"{'N':>12}"
        f"{'estimate':>14}"
        f"{'std':>14}"
        f"{'std error':>14}"
        f"{'runtime [s]':>14}"
    )

    for row in rows:
        print(
            f"{row['method']:<14}"
            f"{row['N']:>12d}"
            f"{row['estimate']:>14.8f}"
            f"{row['sample_std']:>14.8f}"
            f"{row['standard_error']:>14.8f}"
            f"{row['runtime_s']:>14.6f}"
        )

    print()
    print(f"Variance reduction factor : {variance_reduction:.2f}x")
    print(f"Sample reduction factor   : {sample_reduction:.2f}x")
    print(f"Single-run runtime ratio  : {speedup:.2f}x")
    print()
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
