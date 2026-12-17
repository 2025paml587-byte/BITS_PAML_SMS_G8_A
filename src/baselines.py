"""Sequential and parallel clustering benchmarks for prepared PaySim data."""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs
from threadpoolctl import threadpool_limits

from config import (
    CONVERGENCE_TOL,
    DEFAULT_K,
    DTYPE,
    FEATURE_DIM,
    MAX_LLOYD_ITERS,
    MINIBATCH_SIZE,
    PROCESSED_FRAUD_NPY,
    PROCESSED_X_NPY,
    RANDOM_SEED,
    WORKER_COUNTS,
)
from src.evaluation import evaluate_quality as evaluate_quality
from src.parallel_kmeans import ParallelKMeans


class BaselineResult(TypedDict):
    centroids: np.ndarray
    labels: np.ndarray
    wall_time: float
    inertia: float
    n_iters: int


@dataclass
class ComparisonFit:
    method: str
    workers: int
    result: BaselineResult


def fit_comparison(
    X: np.ndarray,
    y_fraud: np.ndarray,
    *,
    k: int = DEFAULT_K,
    seed: int = RANDOM_SEED,
    workers: Sequence[int] = tuple(WORKER_COUNTS),
    comparison_workers: int = 4,
) -> Iterator[ComparisonFit]:
    """Fit the four comparison methods and K-Means|| worker-stability runs."""
    if comparison_workers not in workers or 1 not in workers:
        raise ValueError("The worker grid must include 1 and comparison_workers.")
    for method, result in run_baselines(X, y_fraud, k, seed=seed).items():
        yield ComparisonFit(method, 1, result)

    parallel_workers = [comparison_workers, *(p for p in workers if p != comparison_workers)]
    parallel_configs = [("random", comparison_workers), *(("kmeans||", p) for p in parallel_workers)]
    for init, p in parallel_configs:
        engine = ParallelKMeans(
            n_clusters=k, n_workers=p, init_method=init, random_state=seed, compute_labels=True
        )
        fitted = engine.fit(X)
        if fitted.labels is None:
            raise RuntimeError("ParallelKMeans did not return the requested labels.")
        method = "parallel_random" if init == "random" else "parallel_kmeans||"
        yield ComparisonFit(method, p, {
            "centroids": fitted.centroids,
            "labels": fitted.labels,
            "wall_time": fitted.total_time_s,
            "inertia": fitted.inertia,
            "n_iters": fitted.n_iter,
        })


def run_baselines(
    X: np.ndarray,
    y_fraud: np.ndarray | None = None,
    k: int = DEFAULT_K,
    *,
    seed: int = RANDOM_SEED,
) -> dict[str, BaselineResult]:
    """Fit both baselines on the same prepared matrix and return row-aligned labels.

    The optional fraud vector is checked for shape only. Both fits and the
    full-matrix inertia calculations use the feature matrix alone. Wall times
    cover each estimator's fit, including initialization and final labeling.
    Mini-Batch iterations count epochs over the input, as reported by scikit-learn.
    """
    X = np.ascontiguousarray(X, dtype=DTYPE)
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("X must be a two-dimensional matrix with at least one feature.")
    if not 1 <= k <= X.shape[0]:
        raise ValueError("k must be between 1 and the number of rows in X.")
    if y_fraud is not None and np.shape(y_fraud) != (X.shape[0],):
        raise ValueError("y_fraud must be a one-dimensional vector aligned with X.")

    models = {
        "sequential_kmeanspp": KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=1,
            max_iter=MAX_LLOYD_ITERS,
            tol=CONVERGENCE_TOL,
            algorithm="lloyd",
            random_state=seed,
        ),
        "minibatch_kmeans": MiniBatchKMeans(
            n_clusters=k,
            init="k-means++",
            n_init=1,
            max_iter=100,
            batch_size=MINIBATCH_SIZE,
            compute_labels=True,
            random_state=seed,
        ),
    }

    results: dict[str, BaselineResult] = {}
    with threadpool_limits(limits=1):
        for method, model in models.items():
            start = perf_counter()
            model.fit(X)
            wall_time = perf_counter() - start
            results[method] = {
                "centroids": model.cluster_centers_,
                "labels": model.labels_,
                "wall_time": wall_time,
                "inertia": float(model.inertia_),
                "n_iters": int(model.n_iter_),
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x-path", type=Path, help="Prepared feature .npy file")
    parser.add_argument("--fraud-path", type=Path, help="Aligned isFraud .npy file")
    parser.add_argument("--synthetic-rows", type=int, help="Generate this many synthetic rows")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Number of clusters")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    args = parser.parse_args()

    if args.synthetic_rows is not None:
        if args.x_path is not None or args.fraud_path is not None:
            parser.error("--synthetic-rows cannot be combined with cache paths.")
        if not 1 <= args.k <= args.synthetic_rows:
            parser.error("--synthetic-rows must be at least --k, and --k must be positive.")
        X, _ = make_blobs(
            n_samples=args.synthetic_rows,
            n_features=FEATURE_DIM,
            centers=args.k,
            random_state=args.seed,
        )
        y_fraud = None
        source = "synthetic"
    else:
        if (args.x_path is None) != (args.fraud_path is None):
            parser.error("Provide both --x-path and --fraud-path for a prepared split.")
        x_path = args.x_path or PROCESSED_X_NPY
        fraud_path = args.fraud_path or PROCESSED_FRAUD_NPY
        if not x_path.is_file() or not fraud_path.is_file():
            parser.error(f"Prepared files required at {x_path} and {fraud_path}.")
        X = np.load(x_path, mmap_mode="r", allow_pickle=False)
        y_fraud = np.load(fraud_path, mmap_mode="r", allow_pickle=False)
        if X.ndim != 2 or X.shape[1] != FEATURE_DIM:
            parser.error(f"Prepared features must have shape (n, {FEATURE_DIM}).")
        source = str(x_path)

    try:
        results = run_baselines(X, y_fraud, k=args.k, seed=args.seed)
    except ValueError as error:
        parser.error(str(error))

    print(f"Input {source} | {X.shape[0]:,} rows x {X.shape[1]} features | k={args.k} | seed={args.seed}")
    for method, result in results.items():
        print(
            f"{method} | wall_time_s={result['wall_time']:.6f} | "
            f"inertia={result['inertia']:.6f} | n_iters={result['n_iters']}"
        )


if __name__ == "__main__":
    main()
