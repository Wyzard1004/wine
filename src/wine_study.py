"""Run the paper's Wine experiment and export the table and paired interval."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts import build_baseline

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

from src.analysis import write_json


WIDE_K_GRID = list(range(1, 50, 2))
BOOTSTRAP_DRAWS = 10_000


def run(output_dir: Path, workers: int) -> None:
    results = {}
    for name, k_grid in (("primary", build_baseline.K_GRID), ("wide", WIDE_K_GRID)):
        print(f"Running Wine nested CV with odd k from 1 to {k_grid[-1]}.", flush=True)
        results[name] = build_baseline.run(workers, k_grid)

    table = []
    for name, result in results.items():
        endpoint = result["metadata"]["k_grid"][-1]
        for model in result["models"]:
            table.append({
                "grid": name,
                "representation": model["label"],
                "r": model["r"],
                "mean_error": model["mean_error"],
                "repeat_sd": model["repeat_sd"],
                "mc_se": model["mc_se"],
                "mean_paired_error_reduction": model["mean_paired_error_reduction"],
                "paired_repeat_sd": model["paired_repeat_sd"],
                "paired_mc_se": model["paired_mc_se"],
                "max_k_count": model["selected_k_counts"].get(endpoint, 0),
            })

    y = load_wine().target + 1
    primary = {m["r"]: m for m in results["primary"]["models"]}
    baseline = (np.asarray(primary[0]["predictions"]) == y).mean(axis=0)
    pca_6 = (np.asarray(primary[6]["predictions"]) == y).mean(axis=0)
    differences = pca_6 - baseline
    rng = np.random.default_rng(build_baseline.SEED)
    bootstrap = rng.choice(differences, (BOOTSTRAP_DRAWS, len(y))).mean(axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(output_dir / "wine_nested_cv.csv", index=False, float_format="%.12g")
    pd.DataFrame({
        "sample_id": np.arange(1, len(y) + 1),
        "baseline_correctness": baseline,
        "pca_6_correctness": pca_6,
        "paired_error_reduction": differences,
    }).to_csv(output_dir / "wine_paired_predictions.csv", index=False, float_format="%.12g")
    write_json(output_dir / "wine_repeated_cv.json", {
        "grids": {
            name: {
                "protocol": result["metadata"],
                "full_pca_matches_baseline_predictions_and_k": True,
                "selected_k_counts": {
                    str(model["r"]): model["selected_k_counts"] for model in result["models"]
                },
            }
            for name, result in results.items()
        },
        "paired_bootstrap": {
            "comparison": "standardized_error_minus_pca_6_error",
            "unit": "wine, with correctness averaged over all ten held-out predictions per model",
            "seed": build_baseline.SEED,
            "draws": BOOTSTRAP_DRAWS,
            "mean_paired_error_reduction": float(differences.mean()),
            "percentile_interval_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        },
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=build_baseline.ROOT / "results")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.output_dir, args.workers)


if __name__ == "__main__":
    main()
