"""Run the Member 4 PaySim algorithm comparison, stability, and fraud evaluation."""

import argparse
from collections.abc import Iterable
from itertools import combinations, groupby
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

from config import (
    DEFAULT_K,
    DTYPE,
    EXPECTED_ROWS,
    FEATURE_DIM,
    FIGURES_DIR,
    PROCESSED_FRAUD_NPY,
    PROCESSED_X_NPY,
    TABLES_DIR,
    WORKER_COUNTS,
)
from src.baselines import ComparisonFit, fit_comparison
from src.evaluation import BENCHMARK_SEEDS, evaluate_quality, full_adjusted_rand_index, squared_assignment_distances

METHOD_NAMES = {
    "sequential_kmeanspp": "Sequential K-Means++",
    "minibatch_kmeans": "Mini-Batch",
    "parallel_random": "Parallel random init",
    "parallel_kmeans||": "Parallel K-Means||",
}


def _anomaly_quality(X: np.ndarray, labels: np.ndarray, y: np.ndarray, centroids: np.ndarray):
    """Evaluate centroid distance and a distance-plus-rarity score at fixed alert budgets."""
    distance = np.concatenate(list(squared_assignment_distances(X, labels, centroids.astype(np.float64, copy=False))))
    np.sqrt(distance, out=distance)
    cluster_sizes = np.bincount(labels, minlength=len(centroids))
    cluster_rarity = np.log(len(X) / np.maximum(cluster_sizes, 1))
    centered_rarity = cluster_rarity - np.average(cluster_rarity, weights=cluster_sizes)
    rarity_std = np.sqrt(np.average(centered_rarity**2, weights=cluster_sizes))
    hybrid = (distance - distance.mean()) / (distance.std() or 1)
    hybrid += (centered_rarity / (rarity_std or 1))[labels]
    scores = {"centroid_distance": distance, "distance_plus_rarity": hybrid}
    rows, curves = [], {}
    total_fraud = int(y.sum())

    for method, score in scores.items():
        precision, recall, _ = precision_recall_curve(y, score, drop_intermediate=True)
        average_precision = float(-np.dot(np.diff(recall), precision[:-1]))
        roc_auc = roc_auc_score(y, score)
        order = np.argsort(-score, kind="stable")
        for percentile in (95, 99, 99.9):
            budget = max(1, int(round(len(X) * (100 - percentile) / 100)))
            hits = int(y[order[:budget]].sum())
            rows.append({
                "score": method,
                "n_rows": len(X),
                "cutoff_percentile": percentile,
                "alerts": budget,
                "fraud_detected": hits,
                "precision": hits / budget,
                "recall": hits / total_fraud,
                "f1": 2 * hits / (budget + total_fraud),
                "average_precision": average_precision,
                "roc_auc": roc_auc,
            })
        curves[method] = (recall, precision, average_precision)
    return rows, curves


def evaluate_comparison(
    X: np.ndarray,
    y: np.ndarray,
    runs: Iterable[tuple[int, ComparisonFit]],
    *,
    comparison_workers: int = 4,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Write per-seed quality, all worker-pair comparisons, and reference fraud charts."""
    comparison, stability, profiles = [], [], []
    anomaly, curves = [], {}
    anomaly_seed = None
    fraud_rate = float(y.mean())

    for seed, seed_runs in groupby(runs, key=lambda entry: entry[0]):
        fits = {(fit.method, fit.workers): fit.result for _, fit in seed_runs}
        ref = fits["parallel_kmeans||", comparison_workers]
        seq = fits["sequential_kmeanspp", 1]
        k = len(ref["centroids"])
        exact_inertia = {}
        for method, workers in (
            ("sequential_kmeanspp", 1),
            ("minibatch_kmeans", 1),
            ("parallel_random", comparison_workers),
            ("parallel_kmeans||", comparison_workers),
        ):
            result = fits[method, workers]
            quality = evaluate_quality(
                X, result["labels"], y, centroids=result["centroids"], parallel_labels=ref["labels"], seed=seed
            )
            exact_inertia[method, workers] = quality["inertia"]
            comparison.append({
                "method": method,
                "seed": seed,
                "n_rows": len(X),
                "n_features": X.shape[1],
                "k": k,
                "workers": workers,
                "wall_time_s": result["wall_time"],
                "iterations": result["n_iters"],
                "inertia": quality["inertia"],
                "silhouette_10k": quality["silhouette_10k"],
                "silhouette_rows": quality["silhouette_rows"],
                "davies_bouldin": quality["davies_bouldin"],
                "ari_vs_parallel": quality["ari_vs_parallel"],
                "ari_vs_seq": full_adjusted_rand_index(result["labels"], seq["labels"], k),
            })
            profiles.extend({"method": method, "seed": seed, **row} for row in quality["cluster_profile"])
        parallel = {p: result for (method, p), result in sorted(fits.items()) if method == "parallel_kmeans||"}
        for p, result in parallel.items():
            key = ("parallel_kmeans||", p)
            if key not in exact_inertia:
                center64 = result["centroids"].astype(np.float64, copy=False)
                exact_inertia[key] = sum(
                    float(d.sum()) for d in squared_assignment_distances(X, result["labels"], center64)
                )
        for p, q in combinations(parallel, 2):
            ari = full_adjusted_rand_index(parallel[p]["labels"], parallel[q]["labels"], k)
            stability.append({
                "seed": seed,
                "n_rows": len(X),
                "k": k,
                "workers_a": p,
                "workers_b": q,
                "inertia_a": exact_inertia["parallel_kmeans||", p],
                "inertia_b": exact_inertia["parallel_kmeans||", q],
                "ari": ari,
                "passes_ari_gt_099": ari > 0.99,
            })
        if anomaly_seed is None and 0 < fraud_rate < 1:
            anomaly, curves = _anomaly_quality(X, ref["labels"], y, ref["centroids"])
            anomaly_seed = seed
            for row in anomaly:
                row.update(seed=seed, workers=comparison_workers, k=k)
        print(f"Quality analysis complete for seed {seed}", flush=True)

    comparison_df, profiles_df = pd.DataFrame(comparison), pd.DataFrame(profiles)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(tables_dir / "baselines_cmp.csv", index=False)
    pd.DataFrame(stability).to_csv(tables_dir / "worker_stability.csv", index=False)
    profiles_df.to_csv(tables_dir / "baseline_fraud_profiles.csv", index=False)
    _plot_comparison(comparison_df, figures_dir)
    if anomaly:
        pd.DataFrame(anomaly).to_csv(tables_dir / "anomaly_quality.csv", index=False)
        reference = profiles_df[
            (profiles_df["method"] == "parallel_kmeans||") & (profiles_df["seed"] == anomaly_seed)
        ]
        _plot_fraud(reference, curves, fraud_rate, figures_dir)


def _plot_comparison(comparison: pd.DataFrame, out: Path) -> None:
    names = [METHOD_NAMES[key] for key in METHOD_NAMES]
    colors = ["#345C84", "#498A90", "#777F8B", "#AF662E"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharey=True, layout="constrained")
    grouped = comparison.groupby("method")
    for ax, (metric, label, scale) in zip(axes, (
        ("wall_time_s", "Fit time (s)", 1),
        ("inertia", "Inertia (millions)", 1e6),
        ("silhouette_10k", "Silhouette (10,000 rows)", 1),
    )):
        stats = grouped[metric].agg(["mean", "std"]).reindex(METHOD_NAMES)
        ax.barh(names, stats["mean"] / scale, xerr=stats["std"].fillna(0) / scale, color=colors, capsize=3)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.savefig(out / "quality_algorithm_tradeoffs.png", dpi=300)
    plt.close(fig)


def _plot_fraud(reference: pd.DataFrame, curves: dict, fraud_rate: float, out: Path) -> None:
    by_lift = reference.sort_values("fraud_lift_vs_global")
    labels = [f"Cluster {row.cluster} ({row.risk_tier})" for row in by_lift.itertuples()]
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.barh(labels, by_lift["fraud_lift_vs_global"], color="#345C84")
    ax.axvline(1, color="#5E6266", linestyle="--", label="Global fraud rate")
    ax.set_xlabel("Fraud rate / global fraud rate")
    ax.legend(loc="lower right")
    fig.savefig(out / "quality_cluster_fraud_lift.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    for (recall, precision, ap), name, color in zip(
        curves.values(), ("Centroid distance", "Distance + rarity"), ("#345C84", "#AF662E")
    ):
        ax.plot(recall, precision, label=f"{name} (AP {ap:.4f})", color=color)
    ax.axhline(fraud_rate, color="#5E6266", linestyle="--", label=f"Fraud prevalence ({fraud_rate:.4f})")
    ax.set(xlabel="Fraud recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.savefig(out / "quality_anomaly_precision_recall.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x-path", type=Path)
    parser.add_argument("--fraud-path", type=Path)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=BENCHMARK_SEEDS)
    parser.add_argument("--workers", type=int, nargs="+", default=WORKER_COUNTS)
    args = parser.parse_args()
    if (args.x_path is None) != (args.fraud_path is None):
        parser.error("Provide both --x-path and --fraud-path for a prepared slice.")
    if not {1, 4}.issubset(args.workers) or min(args.workers) < 1:
        parser.error("Use positive worker counts and include 1 and 4 in the grid.")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.workers)) != len(args.workers):
        parser.error("Seeds and worker counts must be distinct.")
    x_path, fraud_path = args.x_path or PROCESSED_X_NPY, args.fraud_path or PROCESSED_FRAUD_NPY
    if not x_path.is_file() or not fraud_path.is_file():
        parser.error(f"Prepared files required at {x_path} and {fraud_path}.")
    X = np.load(x_path, mmap_mode="r", allow_pickle=False)
    y = np.load(fraud_path, mmap_mode="r", allow_pickle=False)
    if X.ndim != 2 or X.shape[1] != FEATURE_DIM or X.dtype != DTYPE or not X.flags.c_contiguous:
        parser.error(f"Expected a C-contiguous float32 matrix with {FEATURE_DIM} features.")
    if args.x_path is None and len(X) != EXPECTED_ROWS:
        parser.error(f"The full benchmark requires {EXPECTED_ROWS:,} rows. Supply explicit paths for a slice.")
    if len(X) < DEFAULT_K:
        parser.error(f"The benchmark requires at least {DEFAULT_K} rows.")
    if y.shape != (len(X),) or y.dtype.kind not in "biu" or y.min() != 0 or y.max() != 1:
        parser.error("Prepared fraud labels must be an aligned binary vector containing both classes.")

    def fit_runs():
        for seed in args.seeds:
            for fit in fit_comparison(X, y, seed=seed, workers=args.workers):
                print(f"Fit {fit.method} at P={fit.workers}, seed {seed}, {fit.result['wall_time']:.2f} s", flush=True)
                yield seed, fit

    evaluate_comparison(X, y, fit_runs(), tables_dir=args.tables_dir, figures_dir=args.figures_dir)


if __name__ == "__main__":
    main()
