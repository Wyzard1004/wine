"""Compare tuned Euclidean k-NN with and without PCA on UCI Multiple Features."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator, StrMethodFormatter
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "multiple-features.zip"
PROTOCOL = ROOT / "data" / "multiple_features_protocol.json"
ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/72/multiple+features.zip"
FEATURE_BLOCKS = (("fou", 76), ("fac", 216), ("kar", 64), ("pix", 240), ("zer", 47), ("mor", 6))


def load_data(archive: Path) -> tuple[np.ndarray, np.ndarray]:
    """Join the six aligned blocks in their documented digit and row order."""
    blocks = []
    with ZipFile(archive) as files:
        for name, width in FEATURE_BLOCKS:
            with files.open(f"mfeat-{name}") as member:
                block = np.loadtxt(member)
            if block.shape != (2000, width) or not np.isfinite(block).all():
                raise ValueError(f"Unexpected shape or values in mfeat-{name}")
            blocks.append(block)
    return np.concatenate(blocks, axis=1), np.repeat(np.arange(10), 200)


def freeze_protocol(archive: Path, path: Path) -> None:
    """Record the split and tuning settings before any model is fitted."""
    _, labels = load_data(archive)
    _, test = train_test_split(np.arange(labels.size), test_size=0.2, stratify=labels, random_state=42)
    protocol = {
        "archive_url": ARCHIVE_URL,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "test_fraction": 0.2,
        "split_seed": 42,
        "cv_folds": 5,
        "cv_seed": 42,
        "component_grid": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        "k_grid": list(range(1, 26, 2)),
        "selection": "Minimize training cross-validation misclassification error; ties favor lower r, then lower k.",
        "test_row_ids": (np.sort(test) + 1).tolist(),
    }
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(protocol, stream, indent=2)
        stream.write("\n")


def predict(train: np.ndarray, labels: np.ndarray, validation: np.ndarray, k: int) -> np.ndarray:
    model = KNeighborsClassifier(n_neighbors=k, weights="uniform", metric="euclidean", algorithm="brute")
    return model.fit(train, labels).predict(validation)


def select_models(features: np.ndarray, labels: np.ndarray, protocol: dict) -> dict:
    """Use only training rows, with all candidates evaluated on the same folds."""
    dimensions = [None, *protocol["component_grid"], features.shape[1]]
    k_grid = protocol["k_grid"]
    errors = {(r, k): [] for r in dimensions for k in k_grid}
    fold_sizes = []
    cv = StratifiedKFold(n_splits=protocol["cv_folds"], shuffle=True, random_state=protocol["cv_seed"])
    for train, validation in cv.split(features, labels):
        fold_sizes.append(len(validation))
        scale = StandardScaler().fit(features[train])
        train_scaled = scale.transform(features[train])
        validation_scaled = scale.transform(features[validation])
        pca = PCA(svd_solver="full").fit(train_scaled)
        train_pca = pca.transform(train_scaled)
        validation_pca = pca.transform(validation_scaled)

        for k in k_grid:
            baseline = predict(train_scaled, labels[train], validation_scaled, k)
            errors[(None, k)].append(int(np.count_nonzero(baseline != labels[validation])))
            for r in dimensions[1:]:
                prediction = predict(train_pca[:, :r], labels[train], validation_pca[:, :r], k)
                errors[(r, k)].append(int(np.count_nonzero(prediction != labels[validation])))
                if r == features.shape[1] and not np.array_equal(prediction, baseline):
                    raise AssertionError("Full PCA and standardized features produced different predictions")

    best_by_dimension = []
    for r in dimensions:
        best_k = min(k_grid, key=lambda k: (sum(errors[(r, k)]), k))
        best_by_dimension.append({
            "components": r,
            "k": best_k,
            "cv_error": sum(errors[(r, best_k)]) / labels.size,
            "fold_errors_by_k": {str(k): errors[(r, k)] for k in k_grid},
        })
    return summarize_cv(best_by_dimension, fold_sizes) | {"full_pca_matches_baseline": True}


def summarize_cv(by_dimension: list[dict], fold_sizes: list[int]) -> dict:
    """Summarize fold variation at the selected k values using shared validation folds."""
    sizes = np.asarray(fold_sizes)
    fold_errors = [np.asarray(score["fold_errors_by_k"][str(score["k"])]) / sizes for score in by_dimension]
    baseline_errors = fold_errors[0]
    scores = [
        score | {
            "cv_fold_sd": float(errors.std(ddof=1)),
            "paired_cv_fold_sd": float((errors - baseline_errors).std(ddof=1)),
        }
        for score, errors in zip(by_dimension, fold_errors, strict=True)
    ]
    baseline = scores[0]
    reduced = min(scores[1:-1], key=lambda score: (score["cv_error"], score["components"], score["k"]))
    keys = ("components", "k", "cv_error", "cv_fold_sd", "paired_cv_fold_sd")
    return {
        "baseline": {key: baseline[key] for key in keys},
        "pca": {key: reduced[key] for key in keys},
        "by_dimension": scores,
        "fold_sizes": fold_sizes,
    }


def evaluate_test(
    features: np.ndarray, labels: np.ndarray, train: np.ndarray, test: np.ndarray, selection: dict
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Refit the two selected models and score each once on the shared test set."""
    scale = StandardScaler().fit(features[train])
    train_scaled = scale.transform(features[train])
    test_scaled = scale.transform(features[test])
    baseline = predict(train_scaled, labels[train], test_scaled, selection["baseline"]["k"])

    pca = PCA(n_components=selection["pca"]["components"], svd_solver="full").fit(train_scaled)
    reduced = predict(pca.transform(train_scaled), labels[train], pca.transform(test_scaled), selection["pca"]["k"])

    return summarize_test(labels[test], baseline, reduced), baseline, reduced


def summarize_test(labels: np.ndarray, baseline: np.ndarray, reduced: np.ndarray) -> dict:
    """Estimate error and paired uncertainty from the two fixed prediction vectors."""
    baseline_correct = baseline == labels
    pca_correct = reduced == labels
    baseline_errors = int(np.count_nonzero(~baseline_correct))
    pca_errors = int(np.count_nonzero(~pca_correct))
    only_baseline_correct = int(np.count_nonzero(baseline_correct & ~pca_correct))
    only_pca_correct = int(np.count_nonzero(pca_correct & ~baseline_correct))
    n = labels.size

    # Each one-sided exact upper bound has 2.5% noncoverage at most.
    # Bounding both discordance probabilities then bounds their difference.
    pca_discordance_upper = binomtest(only_baseline_correct, n, alternative="less").proportion_ci(
        confidence_level=0.975
    ).high
    baseline_discordance_upper = binomtest(only_pca_correct, n, alternative="less").proportion_ci(
        confidence_level=0.975
    ).high
    return {
        "n": n,
        "baseline_errors": baseline_errors,
        "pca_errors": pca_errors,
        "baseline_error": baseline_errors / n,
        "pca_error": pca_errors / n,
        "pca_minus_baseline_error": (pca_errors - baseline_errors) / n,
        "only_baseline_correct": only_baseline_correct,
        "only_pca_correct": only_pca_correct,
        "baseline_error_wilson_95": list(binomtest(baseline_errors, n).proportion_ci(method="wilson")),
        "pca_error_wilson_95": list(binomtest(pca_errors, n).proportion_ci(method="wilson")),
        "pca_minus_baseline_error_conservative_95": [-baseline_discordance_upper, pca_discordance_upper],
    }


def plot_cv(selection: dict, path: Path) -> None:
    scores = selection["by_dimension"][1:-1]
    dimensions = [score["components"] for score in scores]
    errors = [100 * score["cv_error"] for score in scores]
    error_sds = [100 * score["cv_fold_sd"] for score in scores]
    baseline_error = 100 * selection["baseline"]["cv_error"]
    baseline_sd = 100 * selection["baseline"]["cv_fold_sd"]
    selected = selection["pca"]

    figure = Figure(figsize=(5.5, 2.6), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.axhspan(baseline_error - baseline_sd, baseline_error + baseline_sd, color="#765047", alpha=0.12)
    axes.axhline(baseline_error, linestyle="--", color="#765047", linewidth=1.1, label="All 649 features")
    axes.errorbar(dimensions, errors, yerr=error_sds, color="#1d6380", marker="o", markersize=3.5,
                  capsize=2.5, elinewidth=0.9, label="PCA")
    axes.scatter(selected["components"], 100 * selected["cv_error"], s=30, color="#1d6380", zorder=3)
    axes.annotate(
        f"Selected r = {selected['components']}",
        (selected["components"], 100 * selected["cv_error"]),
        xytext=(0, 13), textcoords="offset points", ha="center", fontsize=8, color="#1d6380",
    )
    axes.set_xscale("log", base=2)
    axes.set_yscale("log")
    axes.set_xticks(dimensions, [str(r) for r in dimensions])
    axes.set_yticks([1, 2, 3, 5, 10, 20, 40, 60])
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axes.yaxis.set_minor_locator(NullLocator())
    axes.set(xlabel="PCA components (r)", ylabel="Training CV error (%)")
    axes.tick_params(labelsize=8)
    axes.grid(axis="y", color="#e1e6e8", linewidth=0.55)
    axes.set_axisbelow(True)
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc="upper right", frameon=False, fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=240)


def run(output_dir: Path, archive: Path = ARCHIVE, protocol_path: Path = PROTOCOL) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if hashlib.sha256(archive.read_bytes()).hexdigest() != protocol["archive_sha256"]:
        raise ValueError("The data archive does not match the frozen protocol checksum")
    features, labels = load_data(archive)
    test = np.asarray(protocol["test_row_ids"]) - 1
    expected_test_size = int(labels.size * protocol["test_fraction"])
    if len(np.unique(test)) != expected_test_size or test.size != expected_test_size:
        raise ValueError("Unexpected number of test rows in the frozen protocol")
    if np.any((test < 0) | (test >= labels.size)) or not np.all(np.bincount(labels[test], minlength=10) == 40):
        raise ValueError("The frozen test rows must contain 40 valid examples per digit")
    train = np.setdiff1d(np.arange(labels.size), test)
    with threadpool_limits(limits=1):
        selection = select_models(features[train], labels[train], protocol)
        test_summary, baseline, reduced = evaluate_test(features, labels, train, test, selection)

    result = {
        "dataset": {"samples": labels.size, "features": features.shape[1], "classes": 10},
        "training_samples": int(train.size),
        "training_cv": selection,
        "test": test_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "multiple_features.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    with (output_dir / "multiple_features_test_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["row_id", "digit", "baseline_prediction", "pca_prediction"])
        writer.writerows(zip(test + 1, labels[test], baseline, reduced, strict=True))
    plot_cv(selection, output_dir / "figures" / "multiple_features_cv.png")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--freeze-protocol", action="store_true", help="Write a new protocol without fitting models")
    args = parser.parse_args()
    if args.freeze_protocol:
        freeze_protocol(ARCHIVE, PROTOCOL)
    else:
        result = run(args.output_dir)
        print(json.dumps(result["test"], indent=2))


if __name__ == "__main__":
    main()
