"""Aggregate run-level results into Table 1 of the manuscript.

Usage (from the repository root, after ``python scripts/run_sweep.py``):
    python scripts/summarize_results.py
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

INPUT = Path("results") / "run_level_results.csv"
OUTPUT = Path("results") / "table1_summary.csv"


def main() -> None:
    groups: dict[tuple[int, str], list[tuple[float, float]]] = defaultdict(list)
    with INPUT.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (int(row["dimension"]), row["objective"])
            groups[key].append(
                (float(row["residual_norm"]), float(row["relative_solution_error"]))
            )

    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["dimension", "objective", "runs", "residual_mean", "residual_std",
             "relative_error_mean_pct", "relative_error_std_pct"]
        )
        for (dimension, objective), values in sorted(groups.items()):
            residuals = [v[0] for v in values]
            errors = [v[1] for v in values]
            row = [
                dimension, objective, len(values),
                statistics.mean(residuals), statistics.stdev(residuals),
                statistics.mean(errors), statistics.stdev(errors),
            ]
            writer.writerow(row)
            print(
                f"n={dimension:<3} {objective:<11} "
                f"residual {row[3]:.3f} ± {row[4]:.3f}   "
                f"relative error {row[5]:.2f} ± {row[6]:.2f} %"
            )


if __name__ == "__main__":
    main()
