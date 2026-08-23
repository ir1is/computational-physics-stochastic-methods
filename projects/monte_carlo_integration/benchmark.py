import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from projects.monte_carlo_integration.integration import (
    exact_integral,
    importance_monte_carlo,
    integrand,
    truncated_exponential_pdf,
    uniform_monte_carlo,
)

PROJECT_DIR = Path(__file__).resolve().parent

def percentile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values), q))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark uniform and importance-sampling Monte Carlo integration."
    )
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument(
        "--samples",
        type=int,
        nargs="+",
        default=[1_000, 10_000, 100_000, 1_000_000],
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_DIR / "results",)
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=PROJECT_DIR / "figures",
    )

    args = parser.parse_args()

    if args.seeds < 2:
        raise ValueError("At least two seeds are required.")

    if any(n < 2 for n in args.samples):
        raise ValueError("Every sample size must be at least two.")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    exact = exact_integral()
    raw_rows: list[dict[str, float | int | str]] = []

    for n_samples in args.samples:
        print(f"Running N = {n_samples:,}")

        for seed in range(args.seeds):
            seed_sequence = np.random.SeedSequence(seed)
            uniform_seed, importance_seed = seed_sequence.spawn(2)

            uniform = uniform_monte_carlo(
                n_samples,
                np.random.default_rng(uniform_seed),
            )
            importance = importance_monte_carlo(
                n_samples,
                np.random.default_rng(importance_seed),
            )

            for method, result in (
                ("uniform", uniform),
                ("importance", importance),
            ):
                raw_rows.append(
                    {
                        "method": method,
                        "N": n_samples,
                        "seed": seed,
                        "estimate": result.estimate,
                        "sample_std": result.sample_std,
                        "standard_error": result.standard_error,
                        "absolute_error": abs(result.estimate - exact),
                        "runtime_s": result.runtime_s,
                    }
                )

    raw_path = args.results_dir / "importance_sampling_benchmark_raw.csv"

    with raw_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=raw_rows[0].keys())
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_rows: list[dict[str, float | int | str]] = []

    for method in ("uniform", "importance"):
        for n_samples in args.samples:
            subset = [
                row
                for row in raw_rows
                if row["method"] == method and row["N"] == n_samples
            ]

            estimates = np.array(
                [float(row["estimate"]) for row in subset],
                dtype=float,
            )
            runtimes = [
                float(row["runtime_s"])
                for row in subset
            ]
            standard_errors = np.array(
                [float(row["standard_error"]) for row in subset],
                dtype=float,
            )

            errors = estimates - exact

            bias = float(np.mean(errors))
            rmse = float(np.sqrt(np.mean(errors**2)))
            empirical_std = float(np.std(estimates, ddof=1))
            mean_standard_error = float(np.mean(standard_errors))

            summary_rows.append(
                {
                    "method": method,
                    "N": n_samples,
                    "runs": len(subset),
                    "mean_estimate": float(np.mean(estimates)),
                    "bias": bias,
                    "rmse": rmse,
                    "empirical_std": empirical_std,
                    "mean_standard_error": mean_standard_error,
                    "median_runtime_s": median(runtimes),
                    "runtime_q25_s": percentile(runtimes, 0.25),
                    "runtime_q75_s": percentile(runtimes, 0.75),
                }
            )

    summary_path = args.results_dir / "importance_sampling_benchmark_summary.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    plt.figure()

    for method in ("uniform", "importance"):
        rows = [
            row
            for row in summary_rows
            if row["method"] == method
        ]

        n = np.array([int(row["N"]) for row in rows])
        rmse = np.array([float(row["rmse"]) for row in rows])

        plt.loglog(
            n,
            rmse,
            marker="o",
            label=method,
        )

    reference_n = np.array(args.samples, dtype=float)

    first_uniform = next(
        row
        for row in summary_rows
        if row["method"] == "uniform"
    )

    reference_scale = (
        float(first_uniform["rmse"])
        * np.sqrt(reference_n[0])
        / np.sqrt(reference_n)
    )

    plt.loglog(
        reference_n,
        reference_scale,
        linestyle="--",
        label=r"$N^{-1/2}$ reference",
    )

    plt.xlabel("Number of samples N")
    plt.ylabel("RMSE")
    plt.title("Monte Carlo convergence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        args.figures_dir / "rmse_vs_samples.png",
        dpi=200,
    )
    plt.close()

    plt.figure()

    for method in ("uniform", "importance"):
        rows = [
            row
            for row in summary_rows
            if row["method"] == method
        ]

        runtime = np.array(
            [float(row["median_runtime_s"]) for row in rows]
        )
        rmse = np.array(
            [float(row["rmse"]) for row in rows]
        )

        plt.loglog(
            runtime,
            rmse,
            marker="o",
            label=method,
        )

    plt.xlabel("Median runtime [s]")
    plt.ylabel("RMSE")
    plt.title("Accuracy versus computational cost")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        args.figures_dir / "rmse_vs_runtime.png",
        dpi=200,
    )
    plt.close()

    x = np.linspace(0.0, 1.0, 1000)

    plt.figure()
    plt.plot(
        x,
        integrand(x),
        label=r"$f(x)=e^{-x^2}$",
    )
    plt.plot(
        x,
        truncated_exponential_pdf(x),
        label=r"$p(x)\propto e^{-x}$",
    )
    plt.xlabel("x")
    plt.ylabel("Value")
    plt.title("Integrand and importance-sampling density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        args.figures_dir / "integrand_and_sampling_density.png",
        dpi=200,
    )
    plt.close()

    print()
    print(f"Raw results:     {raw_path}")
    print(f"Summary results: {summary_path}")
    print(f"Figures:         {args.figures_dir}")


if __name__ == "__main__":
    main()
