"""Generate Figures 2 and 3 of the manuscript from the current implementation.

Figure 2: training and validation mean squared residual losses for the
          residual-only model with n = 5, N = 3000, seed 0.
Figure 3: sensitivity of the residual-only n = 5 model to additive zero-mean
          Gaussian noise on the standardized input parameter vector
          (five training seeds x ten noise realizations per nonzero level).

Usage (from the repository root):
    python scripts/make_figures.py

Outputs are written to ``results/``:
    fig_training_loss.pdf / .png
    fig_noise_sensitivity.pdf / .png
    training_history_n5_seed0.csv
    noise_sensitivity_n5.csv          (one row per seed, level, realization)
    noise_sensitivity_n5_summary.csv  (mean and std per noise level)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_generation import generate_dataset  # noqa: E402
from src.residuals import residual  # noqa: E402
from src.train import ExperimentConfig, split_and_standardize, train_experiment  # noqa: E402

DIMENSION = 5
SEEDS = (0, 1, 2, 3, 4)
NOISE_LEVELS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)
REALIZATIONS = 10
OUTPUT = Path("results")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def test_split(config: ExperimentConfig) -> tuple[torch.Tensor, ...]:
    """Rebuild the held-out test split exactly as in ``train_experiment``."""
    parameters, solutions, coefficients, offsets = generate_dataset(
        n=config.dimension,
        num_samples=config.num_samples,
        seed=config.seed,
        iterations=config.fixed_point_iterations,
    )
    splits = split_and_standardize(
        parameters, solutions, coefficients, offsets, seed=config.seed
    )
    return splits["test"]


def mean_residual_norm(
    model: torch.nn.Module,
    parameters: torch.Tensor,
    coefficients: torch.Tensor,
    offsets: torch.Tensor,
) -> float:
    """Average ||F(x_hat; A, b)||_2 over the test instances."""
    model.eval()
    with torch.no_grad():
        predictions = model(parameters)
        values = residual(predictions, coefficients, offsets)
        return float(torch.linalg.vector_norm(values, dim=-1).mean())


def plot_training_history(history: dict[str, list[float]]) -> None:
    epochs = np.arange(1, len(history["training_residual_squared"]) + 1)

    with (OUTPUT / "training_history_n5_seed0.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "training_residual_squared", "validation_residual_squared"])
        for row in zip(
            epochs,
            history["training_residual_squared"],
            history["validation_residual_squared"],
        ):
            writer.writerow(row)

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogy(epochs, history["training_residual_squared"], label="Training", linewidth=1.4)
    ax.semilogy(
        epochs,
        history["validation_residual_squared"],
        label="Validation",
        linewidth=1.4,
        linestyle="--",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Mean $\|F(\hat{x};A,b)\|_2^2$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"fig_training_loss.{suffix}")
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    rows = []

    for seed in SEEDS:
        config = ExperimentConfig(dimension=DIMENSION, objective="residual", seed=seed)
        model, test_metrics, history = train_experiment(config)
        print(f"seed={seed}: test residual norm={test_metrics['residual_norm']:.4f}")

        if seed == 0:
            plot_training_history(history)

        parameters, _, coefficients, offsets = test_split(config)
        for sigma in NOISE_LEVELS:
            for realization in range(REALIZATIONS):
                generator = torch.Generator().manual_seed(
                    10_000 * seed + 100 * realization + int(round(1000 * sigma))
                )
                noise = sigma * torch.randn(parameters.shape, generator=generator)
                # Only the network input is perturbed; residuals use the
                # unperturbed system parameters (A, b).
                value = mean_residual_norm(model, parameters + noise, coefficients, offsets)
                rows.append(
                    {"seed": seed, "sigma": sigma, "realization": realization, "residual_norm": value}
                )

    with (OUTPUT / "noise_sensitivity_n5.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["seed", "sigma", "realization", "residual_norm"])
        writer.writeheader()
        writer.writerows(rows)

    means, stds = [], []
    with (OUTPUT / "noise_sensitivity_n5_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["sigma", "mean_residual_norm", "std_residual_norm", "count"])
        for sigma in NOISE_LEVELS:
            values = np.array([r["residual_norm"] for r in rows if r["sigma"] == sigma])
            means.append(values.mean())
            stds.append(values.std(ddof=1))
            writer.writerow([sigma, values.mean(), values.std(ddof=1), len(values)])
            print(f"sigma={sigma:.2f}: mean={values.mean():.4f}, std={values.std(ddof=1):.4f}")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.errorbar(NOISE_LEVELS, means, yerr=stds, marker="o", capsize=3, linewidth=1.4)
    ax.set_xlabel(r"Noise standard deviation $\sigma$ (standardized input)")
    ax.set_ylabel(r"Mean $\|F(\hat{x};A,b)\|_2$")
    ax.grid(True, alpha=0.3)
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"fig_noise_sensitivity.{suffix}")
    plt.close(fig)


if __name__ == "__main__":
    main()
