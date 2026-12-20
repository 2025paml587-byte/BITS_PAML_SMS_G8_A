"""
Post-Hoc Cluster Fraud Enrichment & Stability Evaluation for Assignment 3 (Task T-11).
Evaluates Fraud Lift, Recall@Top-1/Top-2 Clusters, and PR-AUC across 3 deterministic
seeds (42, 100, 2026) for Distributed K-Means||, Sequential k-means++, Random-Init,
and Mini-Batch K-Means without modifying frozen Assignment 2 modules.

Usage (from repository root):
    python -m src.a3.fraud_enrichment
    python -m src.a3.fraud_enrichment --synthetic-rows 50000
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    A3_TABLES_DIR,
    CHUNK_ROWS,
    CONVERGENCE_TOL,
    DEFAULT_K,
    DTYPE,
    EXPECTED_ROWS,
    FEATURE_DIM,
    KMEANS_PARALLEL_ROUNDS,
    MAX_LLOYD_ITERS,
    MINIBATCH_SIZE,
    OVERSAMPLING_FACTOR,
    RANDOM_SEED,
)
from src.a3.shard_manager import load_processed_paysim, verify_base_dataset
from src.parallel_kmeans import ParallelKMeans

A3_SEEDS = [42, 100, 2026]


def assign_nearest_centroids_chunked(
    X: np.ndarray,
    centroids: np.ndarray,
    chunk_rows: int = CHUNK_ROWS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assign each row in X to its nearest centroid in memory-bounded chunks.
    Returns (labels, min_sq_distances).
    """
    n = X.shape[0]
    labels = np.empty(n, dtype=np.int32)
    min_dists = np.empty(n, dtype=np.float32)
    c_norm = np.sum(centroids ** 2, axis=1, keepdims=True).T

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        chunk = X[start:end]
        x_norm = np.sum(chunk ** 2, axis=1, keepdims=True)
        dist_sq = np.maximum(0.0, x_norm + c_norm - 2.0 * (chunk @ centroids.T))
        idx = np.argmin(dist_sq, axis=1)
        labels[start:end] = idx
        min_dists[start:end] = dist_sq[np.arange(end - start), idx]

    return labels, min_dists


def compute_cluster_fraud_metrics(
    labels: np.ndarray,
    y_fraud: np.ndarray,
    k: int = DEFAULT_K,
) -> Dict[str, float]:
    """
    Compute post-hoc fraud enrichment metrics from unsupervised cluster assignments:
      - top1_fraud_lift: (fraud rate of highest-risk cluster) / (global fraud rate)
      - recall_top1_pct: % of all fraud captured in the single highest-risk cluster
      - recall_top2_pct: % of all fraud captured in the top 2 highest-risk clusters
      - precision_top1_pct: % of transactions in highest-risk cluster that are fraud
      - cluster_density_pr_auc: PR-AUC scoring each transaction by its cluster's fraud rate
    """
    total_rows = len(y_fraud)
    total_frauds = int(np.sum(y_fraud))
    global_fraud_rate = total_frauds / max(total_rows, 1)

    cluster_rates = np.zeros(k, dtype=np.float64)
    cluster_frauds = np.zeros(k, dtype=np.int64)
    cluster_sizes = np.zeros(k, dtype=np.int64)

    for c in range(k):
        mask = labels == c
        size_c = int(np.sum(mask))
        fraud_c = int(np.sum(y_fraud[mask])) if size_c > 0 else 0
        cluster_sizes[c] = size_c
        cluster_frauds[c] = fraud_c
        cluster_rates[c] = (fraud_c / size_c) if size_c > 0 else 0.0

    ranked_clusters = np.argsort(-cluster_rates)
    top1_c = int(ranked_clusters[0])
    top2_c = int(ranked_clusters[1]) if k > 1 else top1_c

    top1_rate = cluster_rates[top1_c]
    top1_lift = (top1_rate / global_fraud_rate) if global_fraud_rate > 0 else 0.0
    recall_top1 = (cluster_frauds[top1_c] / max(total_frauds, 1)) * 100.0
    recall_top2 = (
        (cluster_frauds[top1_c] + (cluster_frauds[top2_c] if k > 1 else 0))
        / max(total_frauds, 1)
    ) * 100.0
    precision_top1 = top1_rate * 100.0

    row_risk_scores = cluster_rates[labels]
    pr_auc = float(average_precision_score(y_fraud, row_risk_scores)) if total_frauds > 0 else 0.0

    return {
        "top1_cluster_id": top1_c,
        "top1_cluster_size": int(cluster_sizes[top1_c]),
        "top1_fraud_lift": round(float(top1_lift), 3),
        "recall_top1_pct": round(float(recall_top1), 2),
        "recall_top2_pct": round(float(recall_top2), 2),
        "precision_top1_pct": round(float(precision_top1), 4),
        "cluster_density_pr_auc": round(pr_auc, 5),
    }


def _fit_variant(
    variant: str,
    X: np.ndarray,
    k: int,
    seed: int,
    n_workers: int = 4,
) -> Tuple[np.ndarray, float, int]:
    """Fit one clustering variant and return (centroids, fit_time_s, iterations)."""
    t0 = time.perf_counter()
    if variant == "Distributed K-Means|| (P=4)":
        model = ParallelKMeans(
            n_clusters=k,
            n_workers=n_workers,
            init_method="kmeans||",
            oversample_factor=OVERSAMPLING_FACTOR,
            init_rounds=KMEANS_PARALLEL_ROUNDS,
            max_iter=MAX_LLOYD_ITERS,
            tol=CONVERGENCE_TOL,
            random_state=seed,
        )
        res = model.fit(X)
        centroids = np.asarray(
            getattr(model, "cluster_centers_", getattr(res, "centroids", None)),
            dtype=DTYPE,
        )
        iters = int(getattr(model, "n_iter_", getattr(res, "n_iter", -1)))

    elif variant == "Parallel Random-Init (P=4)":
        model = ParallelKMeans(
            n_clusters=k,
            n_workers=n_workers,
            init_method="random",
            max_iter=MAX_LLOYD_ITERS,
            tol=CONVERGENCE_TOL,
            random_state=seed,
        )
        res = model.fit(X)
        centroids = np.asarray(
            getattr(model, "cluster_centers_", getattr(res, "centroids", None)),
            dtype=DTYPE,
        )
        iters = int(getattr(model, "n_iter_", getattr(res, "n_iter", -1)))
        model.fit(X)
        centroids = np.asarray(model.cluster_centers_, dtype=DTYPE)
        iters = int(getattr(model, "n_iter_", -1))

    elif variant == "Sequential k-means++ (P=1)":
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=1,
            max_iter=MAX_LLOYD_ITERS,
            tol=CONVERGENCE_TOL,
            random_state=seed,
        )
        km.fit(X)
        centroids = np.asarray(km.cluster_centers_, dtype=DTYPE)
        iters = int(km.n_iter_)

    elif variant == "Mini-Batch K-Means (b=20k)":
        mbk = MiniBatchKMeans(
            n_clusters=k,
            init="k-means++",
            batch_size=MINIBATCH_SIZE,
            n_init=1,
            max_iter=MAX_LLOYD_ITERS,
            tol=CONVERGENCE_TOL,
            random_state=seed,
        )
        mbk.fit(X)
        centroids = np.asarray(mbk.cluster_centers_, dtype=DTYPE)
        iters = int(mbk.n_iter_)

    else:
        raise ValueError(f"Unknown clustering variant: {variant}")

    fit_time_s = time.perf_counter() - t0
    return centroids, fit_time_s, iters


def run_fraud_enrichment_study(
    X: np.ndarray,
    y_fraud: np.ndarray,
    seeds: Optional[List[int]] = None,
    k: int = DEFAULT_K,
    n_workers: int = 4,
) -> pd.DataFrame:
    """
    Execute post-hoc fraud enrichment evaluation across all variants and seeds.
    Returns a detailed DataFrame with per-seed rows and summary rows.
    """
    if seeds is None:
        seeds = A3_SEEDS

    variants = [
        "Distributed K-Means|| (P=4)",
        "Parallel Random-Init (P=4)",
        "Sequential k-means++ (P=1)",
        "Mini-Batch K-Means (b=20k)",
    ]

    records: List[Dict[str, object]] = []
    for variant in variants:
        for seed in seeds:
            print(f"[RUN] {variant} | seed={seed} ...")
            centroids, fit_time_s, iters = _fit_variant(
                variant=variant, X=X, k=k, seed=seed, n_workers=n_workers
            )
            labels, min_dists = assign_nearest_centroids_chunked(X, centroids)
            wcss = float(np.sum(min_dists))
            metrics = compute_cluster_fraud_metrics(labels=labels, y_fraud=y_fraud, k=k)

            row: Dict[str, object] = {
                "record_type": "seed_run",
                "variant": variant,
                "seed": str(seed),
                "k": k,
                "fit_time_s": round(fit_time_s, 3),
                "iterations": iters,
                "final_wcss": round(wcss, 2),
                **metrics,
            }
            records.append(row)
            print(
                f"      -> WCSS={wcss:,.1f} | Top-1 Lift={metrics['top1_fraud_lift']:.2f}x | "
                f"Recall@Top-1={metrics['recall_top1_pct']:.1f}% | "
                f"Recall@Top-2={metrics['recall_top2_pct']:.1f}%"
            )

    df_runs = pd.DataFrame(records)

    summary_rows: List[Dict[str, object]] = []
    for variant in variants:
        sub = df_runs[df_runs["variant"] == variant]
        summary_rows.append(
            {
                "record_type": "summary_mean_std",
                "variant": variant,
                "seed": "mean+/-std",
                "k": k,
                "fit_time_s": round(float(sub["fit_time_s"].mean()), 3),
                "iterations": round(float(sub["iterations"].mean()), 1),
                "final_wcss": round(float(sub["final_wcss"].mean()), 2),
                "top1_cluster_id": -1,
                "top1_cluster_size": int(round(sub["top1_cluster_size"].mean())),
                "top1_fraud_lift": round(float(sub["top1_fraud_lift"].mean()), 3),
                "recall_top1_pct": round(float(sub["recall_top1_pct"].mean()), 2),
                "recall_top2_pct": round(float(sub["recall_top2_pct"].mean()), 2),
                "precision_top1_pct": round(float(sub["precision_top1_pct"].mean()), 4),
                "cluster_density_pr_auc": round(float(sub["cluster_density_pr_auc"].mean()), 5),
                "top1_fraud_lift_std": round(float(sub["top1_fraud_lift"].std(ddof=1)), 3),
                "recall_top1_pct_std": round(float(sub["recall_top1_pct"].std(ddof=1)), 2),
                "recall_top2_pct_std": round(float(sub["recall_top2_pct"].std(ddof=1)), 2),
            }
        )

    df_all = pd.concat([df_runs, pd.DataFrame(summary_rows)], ignore_index=True)
    return df_all

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Assignment 3 Task T-11 Post-Hoc Fraud Enrichment Stability Audit."
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        help="Optional synthetic row count for fast smoke testing without PaySim .npy files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 72)
    print("Assignment 3 (T-11) — Multi-Seed Cluster Fraud Enrichment Audit")
    print("=" * 72)

    if args.synthetic_rows is not None:
        rng = np.random.default_rng(RANDOM_SEED)
        X = rng.standard_normal((args.synthetic_rows, FEATURE_DIM)).astype(DTYPE)
        y_fraud = (rng.random(args.synthetic_rows) < 0.0013).astype(np.int8)
        verify_base_dataset(X=X, y_fraud=y_fraud, expected_rows=args.synthetic_rows)
    else:
        X_mmap, y_mmap = load_processed_paysim(mmap_mode="r")
        verify_base_dataset(X=X_mmap, y_fraud=y_mmap, expected_rows=EXPECTED_ROWS)
        X = np.ascontiguousarray(X_mmap)
        y_fraud = np.ascontiguousarray(y_mmap)

    df_results = run_fraud_enrichment_study(X=X, y_fraud=y_fraud, seeds=A3_SEEDS)
    out_path = A3_TABLES_DIR / "a3_fraud_enrichment.csv"
    df_results.to_csv(out_path, index=False)

    print("-" * 72)
    print(f"Saved multi-seed fraud enrichment results to: {out_path}")


if __name__ == "__main__":
    main()
