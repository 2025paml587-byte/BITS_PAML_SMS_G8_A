"""
Strong & Weak Scaling Benchmark Runners for Assignment 3 (Tasks T-07 & T-08).
Executes EXP-02 (Strong Scaling across P in {1, 2, 4, 8}) and EXP-03 (Weak Scaling
at constant 1,590,655 rows/worker across P in {1, 2, 4}) over 3 deterministic seeds.
"""

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CONVERGENCE_TOL,
    DEFAULT_K,
    DTYPE,
    KMEANS_PARALLEL_ROUNDS,
    MAX_LLOYD_ITERS,
    OVERSAMPLING_FACTOR,
    WORKER_COUNTS,
)
from src.a3.shard_manager import get_weak_scaling_slice
from src.a3.telemetry import run_instrumented_kmeans

A3_SEEDS = [42, 100, 2026]


def run_strong_scaling_exp02(
    X: np.ndarray,
    worker_counts: Optional[List[int]] = None,
    seeds: Optional[List[int]] = None,
    k: int = DEFAULT_K,
) -> pd.DataFrame:
    """
    EXP-02: Strong Scaling at fixed dataset size n across P in {1, 2, 4, 8} and 3 seeds.
    Computes Speedup S(P) = T_seed(1) / T_seed(P), Efficiency E(P) = S(P) / P * 100%,
    and aggregates mean +/- std across seeds.
    """
    if worker_counts is None:
        worker_counts = list(WORKER_COUNTS)
    if seeds is None:
        seeds = A3_SEEDS

    raw_records: List[Dict[str, object]] = []
    baseline_t1: Dict[int, float] = {}

    for seed in seeds:
        for p in sorted(worker_counts):
            print(f"[EXP-02 Strong] P={p} | seed={seed} | n={X.shape[0]:,} ...")
            _, summary = run_instrumented_kmeans(
                X=X,
                n_clusters=k,
                n_workers=p,
                init_method="kmeans||",
                oversample_factor=OVERSAMPLING_FACTOR,
                init_rounds=KMEANS_PARALLEL_ROUNDS,
                max_iter=MAX_LLOYD_ITERS,
                tol=CONVERGENCE_TOL,
                random_state=seed,
            )
            if p == 1:
                baseline_t1[seed] = summary.total_time_s
            t1 = baseline_t1.get(seed, summary.total_time_s)
            speedup = t1 / max(summary.total_time_s, 1e-9)
            efficiency_pct = (speedup / p) * 100.0
            throughput_m_rows = (X.shape[0] / 1e6) / max(summary.total_time_s, 1e-9)

            row = asdict(summary)
            row.pop("per_iteration", None)
            row.update(
                {
                    "record_type": "seed_run",
                    "experiment": "EXP-02_StrongScaling",
                    "seed_label": str(seed),
                    "speedup_s_p": round(speedup, 3),
                    "efficiency_e_p_pct": round(efficiency_pct, 2),
                    "throughput_m_rows_s": round(throughput_m_rows, 3),
                }
            )
            raw_records.append(row)
            print(
                f"   -> T={summary.total_time_s:.3f}s | S(P)={speedup:.2f}x | "
                f"E(P)={efficiency_pct:.1f}% | Barrier={summary.barrier_share_pct:.1f}%"
            )

    df_runs = pd.DataFrame(raw_records)
    summary_rows: List[Dict[str, object]] = []
    for p in sorted(worker_counts):
        sub = df_runs[df_runs["n_workers"] == p]
        summary_rows.append(
            {
                "record_type": "summary_mean_std",
                "experiment": "EXP-02_StrongScaling",
                "n_rows": int(sub["n_rows"].iloc[0]),
                "d_features": int(sub["d_features"].iloc[0]),
                "k_clusters": k,
                "n_workers": p,
                "init_method": "kmeans||",
                "seed": -1,
                "seed_label": "mean+/-std",
                "iterations": round(float(sub["iterations"].mean()), 1),
                "init_s": round(float(sub["init_s"].mean()), 4),
                "compute_s": round(float(sub["compute_s"].mean()), 4),
                "barrier_wait_s": round(float(sub["barrier_wait_s"].mean()), 4),
                "total_time_s": round(float(sub["total_time_s"].mean()), 4),
                "total_time_std_s": round(float(sub["total_time_s"].std(ddof=1)), 4),
                "barrier_share_pct": round(float(sub["barrier_share_pct"].mean()), 2),
                "ipc_bytes_per_iter": int(sub["ipc_bytes_per_iter"].iloc[0]),
                "total_ipc_bytes": int(round(sub["total_ipc_bytes"].mean())),
                "peak_rss_mb": round(float(sub["peak_rss_mb"].mean()), 2),
                "final_inertia": round(float(sub["final_inertia"].mean()), 2),
                "speedup_s_p": round(float(sub["speedup_s_p"].mean()), 3),
                "speedup_std": round(float(sub["speedup_s_p"].std(ddof=1)), 3),
                "efficiency_e_p_pct": round(float(sub["efficiency_e_p_pct"].mean()), 2),
                "throughput_m_rows_s": round(float(sub["throughput_m_rows_s"].mean()), 3),
            }
        )

    return pd.concat([df_runs, pd.DataFrame(summary_rows)], ignore_index=True)

def run_weak_scaling_exp03(
    X_full: np.ndarray,
    weak_workers: Optional[List[int]] = None,
    seeds: Optional[List[int]] = None,
    k: int = DEFAULT_K,
) -> pd.DataFrame:
    """
    EXP-03: Weak Scaling at constant load (n/P = 1,590,655 rows/worker for full PaySim)
    across P in {1, 2, 4} (25%, 50%, 100% deterministic slices) and 3 seeds.
    Computes Weak Efficiency E_weak(P) = T_seed(1) / T_seed(P) * 100%.
    """
    import gc
    import inspect

    if weak_workers is None:
        weak_workers = [1, 2, 4]
    if seeds is None:
        seeds = A3_SEEDS

    raw_records: List[Dict[str, object]] = []
    baseline_t1: Dict[int, float] = {}
    sig = inspect.signature(get_weak_scaling_slice)

    for seed in seeds:
        for p in sorted(weak_workers):
            gc.collect()
            if "base_workers" in sig.parameters:
                X_slice = get_weak_scaling_slice(X_full, n_workers=p, base_workers=max(weak_workers))
            elif "fraction" in sig.parameters:
                X_slice = get_weak_scaling_slice(X_full, fraction=p / max(weak_workers))
            else:
                try:
                    X_slice = get_weak_scaling_slice(X_full, p)
                except TypeError:
                    n_sub = int(round(X_full.shape[0] * (p / max(weak_workers))))
                    X_slice = X_full[:n_sub]

            if isinstance(X_slice, tuple):
                X_slice = X_slice[0]
            X_slice = np.ascontiguousarray(X_slice)
            rows_per_worker = X_slice.shape[0] // p
            print(
                f"[EXP-03 Weak] P={p} | seed={seed} | n={X_slice.shape[0]:,} "
                f"({rows_per_worker:,} rows/worker) ..."
            )
            _, summary = run_instrumented_kmeans(
                X=X_slice,
                n_clusters=k,
                n_workers=p,
                init_method="kmeans||",
                oversample_factor=OVERSAMPLING_FACTOR,
                init_rounds=KMEANS_PARALLEL_ROUNDS,
                max_iter=MAX_LLOYD_ITERS,
                tol=CONVERGENCE_TOL,
                random_state=seed,
            )
            if p == 1:
                baseline_t1[seed] = summary.total_time_s
            t1 = baseline_t1.get(seed, summary.total_time_s)
            weak_eff_pct = (t1 / max(summary.total_time_s, 1e-9)) * 100.0
            throughput_m_rows = (X_slice.shape[0] / 1e6) / max(summary.total_time_s, 1e-9)

            row = asdict(summary)
            row.pop("per_iteration", None)
            row.update(
                {
                    "record_type": "seed_run",
                    "experiment": "EXP-03_WeakScaling",
                    "seed_label": str(seed),
                    "rows_per_worker": rows_per_worker,
                    "weak_efficiency_pct": round(weak_eff_pct, 2),
                    "throughput_m_rows_s": round(throughput_m_rows, 3),
                }
            )
            raw_records.append(row)
            print(
                f"   -> T={summary.total_time_s:.3f}s | E_weak(P)={weak_eff_pct:.1f}% | "
                f"Throughput={throughput_m_rows:.2f} M rows/s"
            )

    df_runs = pd.DataFrame(raw_records)
    summary_rows: List[Dict[str, object]] = []
    for p in sorted(weak_workers):
        sub = df_runs[df_runs["n_workers"] == p]
        summary_rows.append(
            {
                "record_type": "summary_mean_std",
                "experiment": "EXP-03_WeakScaling",
                "n_rows": int(sub["n_rows"].iloc[0]),
                "rows_per_worker": int(sub["rows_per_worker"].iloc[0]),
                "d_features": int(sub["d_features"].iloc[0]),
                "k_clusters": k,
                "n_workers": p,
                "init_method": "kmeans||",
                "seed": -1,
                "seed_label": "mean+/-std",
                "iterations": round(float(sub["iterations"].mean()), 1),
                "init_s": round(float(sub["init_s"].mean()), 4),
                "compute_s": round(float(sub["compute_s"].mean()), 4),
                "barrier_wait_s": round(float(sub["barrier_wait_s"].mean()), 4),
                "total_time_s": round(float(sub["total_time_s"].mean()), 4),
                "total_time_std_s": round(float(sub["total_time_s"].std(ddof=1)), 4),
                "barrier_share_pct": round(float(sub["barrier_share_pct"].mean()), 2),
                "ipc_bytes_per_iter": int(sub["ipc_bytes_per_iter"].iloc[0]),
                "total_ipc_bytes": int(round(sub["total_ipc_bytes"].mean())),
                "peak_rss_mb": round(float(sub["peak_rss_mb"].mean()), 2),
                "final_inertia": round(float(sub["final_inertia"].mean()), 2),
                "weak_efficiency_pct": round(float(sub["weak_efficiency_pct"].mean()), 2),
                "weak_efficiency_std": round(float(sub["weak_efficiency_pct"].std(ddof=1)), 2),
                "throughput_m_rows_s": round(float(sub["throughput_m_rows_s"].mean()), 3),
            }
        )

    return pd.concat([df_runs, pd.DataFrame(summary_rows)], ignore_index=True)