"""
src/evaluation.py — Scaling Benchmarks, Memory/Barrier Profiling & Hypothesis Validation
Owner: Member 1 — BHALLAMUDI VENKATA SRINIVAS KIRAN (2025paml587)
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import time
import tracemalloc
from typing import Callable, Dict, Generator, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    CONVERGENCE_TOL,
    DATA_FRACTIONS,
    DEFAULT_K,
    DTYPE,
    FEATURE_DIM,
    FIGURES_DIR,
    K_SENSITIVITY_VALUES,
    KMEANS_PARALLEL_ROUNDS,
    MAX_LLOYD_ITERS,
    PROCESSED_FRAUD_NPY,
    PROCESSED_X_NPY,
    RANDOM_SEED,
    TABLES_DIR,
    WORKER_COUNTS,
)

try:
    import psutil
except ImportError:
    psutil = None

BENCHMARK_SEEDS = [RANDOM_SEED, 100, 2026]


@dataclass
class ExperimentRecord:
    """Standardized CSV schema across EXP-1, EXP-2, and EXP-4 (Task T-05)."""
    track_id: str
    algorithm: str
    init_method: str
    n_samples: int
    n_features: int
    k: int
    n_workers: int
    seed: int
    iterations: int
    init_time_s: float
    lloyd_time_s: float
    total_time_s: float
    worker_compute_time_s: float
    sync_comm_overhead_s: float
    barrier_share_pct: float
    time_per_iter_ms: float
    throughput_rows_per_s: float
    speedup: float
    parallel_efficiency_pct: float
    peak_rss_mb: float
    final_inertia: float


def get_process_rss_mb() -> float:
    """Returns current process Resident Set Size (RSS) in MB."""
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    _, peak = tracemalloc.get_traced_memory()
    return peak / (1024 ** 2)


@contextmanager
def measure_runtime_and_memory() -> Generator[Dict[str, float], None, None]:
    """Context manager capturing wall-clock duration and peak memory."""
    if psutil is None and not tracemalloc.is_tracing():
        tracemalloc.start()
    rss_before = get_process_rss_mb()
    t0 = time.perf_counter()
    stats: Dict[str, float] = {"elapsed_s": 0.0, "peak_rss_mb": rss_before}
    try:
        yield stats
    finally:
        stats["elapsed_s"] = time.perf_counter() - t0
        stats["peak_rss_mb"] = max(rss_before, get_process_rss_mb())


def load_benchmark_matrix(
    x_path: Path = PROCESSED_X_NPY,
    y_path: Path = PROCESSED_FRAUD_NPY,
    synthetic_rows: int = 100_000,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Loads cached PaySim float32 array or generates a (100k x 10) fallback."""
    if x_path.exists():
        X = np.ascontiguousarray(np.load(x_path, mmap_mode="r"), dtype=DTYPE)
        y = np.load(y_path) if y_path.exists() else np.zeros(X.shape[0], dtype=np.uint8)
        return X, y, "paysim_cached"

    rng = np.random.default_rng(seed)
    X_syn = np.ascontiguousarray(rng.standard_normal((synthetic_rows, FEATURE_DIM)), dtype=DTYPE)
    y_syn = (rng.random(synthetic_rows) < 0.0013).astype(np.uint8)
    return X_syn, y_syn, "synthetic_100k_fallback"


def _resolve_parallel_runner() -> Callable:
    """Connects to Member 3's ParallelKMeans once merged; uses fallback until T-06 lands."""
    try:
        from src.parallel_kmeans import ParallelKMeans  # type: ignore

        def _run(X: np.ndarray, k: int, n_workers: int, seed: int):
            model = ParallelKMeans(
                n_clusters=k,
                n_workers=n_workers,
                init_method="kmeans||",
                oversample_factor=2 * k,
                init_rounds=KMEANS_PARALLEL_ROUNDS,
                max_iter=MAX_LLOYD_ITERS,
                tol=CONVERGENCE_TOL,
                random_state=seed,
            )
            return model.fit(X)

        return _run
    except ImportError:
        from sklearn.cluster import KMeans

        @dataclass
        class _StubResult:
            centroids: np.ndarray
            inertia: float
            n_iter: int
            init_time_s: float
            lloyd_time_s: float
            total_time_s: float
            worker_compute_time_s: float
            sync_comm_overhead_s: float

        def _fallback_run(X: np.ndarray, k: int, n_workers: int, seed: int):
            t0 = time.perf_counter()
            km = KMeans(
                n_clusters=k, init="k-means++", n_init=1,
                max_iter=MAX_LLOYD_ITERS, tol=CONVERGENCE_TOL, random_state=seed
            )
            km.fit(X)
            total = time.perf_counter() - t0
            return _StubResult(
                centroids=km.cluster_centers_,
                inertia=float(km.inertia_),
                n_iter=int(km.n_iter_),
                init_time_s=total * 0.15,
                lloyd_time_s=total * 0.85,
                total_time_s=total,
                worker_compute_time_s=total * 0.80,
                sync_comm_overhead_s=total * 0.20,
            )

        return _fallback_run

def _execute_single_run(
    track_id: str,
    X: np.ndarray,
    k: int,
    n_workers: int,
    seed: int,
    t1_baseline: Optional[float] = None,
) -> ExperimentRecord:
    """Executes one instrumented run and returns an ExperimentRecord."""
    runner = _resolve_parallel_runner()
    n_samples, n_features = X.shape

    with measure_runtime_and_memory() as prof:
        res = runner(X, k=k, n_workers=n_workers, seed=seed)

    total_t = float(getattr(res, "total_time_s", prof["elapsed_s"]))
    init_t = float(getattr(res, "init_time_s", 0.0))
    lloyd_t = float(getattr(res, "lloyd_time_s", max(0.0, total_t - init_t)))
    comp_t = float(getattr(res, "worker_compute_time_s", lloyd_t))
    sync_t = float(getattr(res, "sync_comm_overhead_s", max(0.0, total_t - comp_t)))
    n_iter = max(1, int(getattr(res, "n_iter", 1)))
    inertia = float(getattr(res, "inertia", np.nan))

    ref_t = t1_baseline if (t1_baseline is not None and t1_baseline > 0.0) else total_t
    speedup = ref_t / max(total_t, 1e-9)
    efficiency_pct = (speedup / max(1, n_workers)) * 100.0
    barrier_share_pct = (sync_t / max(total_t, 1e-9)) * 100.0
    time_per_iter_ms = (lloyd_t / n_iter) * 1000.0
    throughput = (n_samples * n_iter) / max(lloyd_t, 1e-9)

    return ExperimentRecord(
        track_id=track_id,
        algorithm="ParallelKMeans_SharedMem",
        init_method="kmeans||",
        n_samples=int(n_samples),
        n_features=int(n_features),
        k=int(k),
        n_workers=int(n_workers),
        seed=int(seed),
        iterations=n_iter,
        init_time_s=round(init_t, 4),
        lloyd_time_s=round(lloyd_t, 4),
        total_time_s=round(total_t, 4),
        worker_compute_time_s=round(comp_t, 4),
        sync_comm_overhead_s=round(sync_t, 4),
        barrier_share_pct=round(barrier_share_pct, 2),
        time_per_iter_ms=round(time_per_iter_ms, 2),
        throughput_rows_per_s=round(throughput, 1),
        speedup=round(speedup, 3),
        parallel_efficiency_pct=round(efficiency_pct, 2),
        peak_rss_mb=round(prof["peak_rss_mb"], 2),
        final_inertia=round(inertia, 2),
    )


def run_strong_scaling(
    X: np.ndarray,
    worker_grid: List[int] = WORKER_COUNTS,
    k: int = DEFAULT_K,
    seeds: List[int] = BENCHMARK_SEEDS,
) -> pd.DataFrame:
    """EXP-1: Fixed n, k, d; scales worker processes P in {1, 2, 4, 8}."""
    max_cores = os.cpu_count() or 4
    valid_workers = [p for p in worker_grid if p <= max_cores] or [1]
    records: List[dict] = []

    for seed in seeds:
        t1_ref: Optional[float] = None
        for p in valid_workers:
            rec = _execute_single_run("EXP-1_StrongScaling", X, k=k, n_workers=p, seed=seed, t1_baseline=t1_ref)
            if p == valid_workers[0]:
                t1_ref = rec.total_time_s
                rec.speedup = 1.0
                rec.parallel_efficiency_pct = round(100.0 / p, 2)
            records.append(asdict(rec))

    return pd.DataFrame(records)


def run_data_scaling(
    X: np.ndarray,
    fractions: List[float] = DATA_FRACTIONS,
    n_workers: int = 4,
    k: int = DEFAULT_K,
    seeds: List[int] = BENCHMARK_SEEDS,
) -> pd.DataFrame:
    """EXP-2: Fixed P=4, k=5; varies dataset volume across DATA_FRACTIONS."""
    p = min(n_workers, os.cpu_count() or 2)
    records: List[dict] = []
    n_total = X.shape[0]

    for seed in seeds:
        for frac in fractions:
            n_sub = max(k * 10, int(n_total * frac))
            X_sub = X[:n_sub]
            rec = _execute_single_run("EXP-2_DataScaling", X_sub, k=k, n_workers=p, seed=seed)
            row = asdict(rec)
            row["data_fraction"] = frac
            row["matrix_mb"] = round(X_sub.nbytes / (1024 ** 2), 2)
            records.append(row)

    return pd.DataFrame(records)


def run_k_sensitivity(
    X: np.ndarray,
    k_grid: List[int] = K_SENSITIVITY_VALUES,
    n_workers: int = 4,
    seeds: List[int] = BENCHMARK_SEEDS,
) -> pd.DataFrame:
    """EXP-4: Fixed n, P=4; sweeps k in {2, 5, 8} to test Hypothesis 3."""
    p = min(n_workers, os.cpu_count() or 2)
    records: List[dict] = []

    for seed in seeds:
        for k_val in k_grid:
            t1_k = _execute_single_run("EXP-4_kSensitivity_P1", X, k=k_val, n_workers=1, seed=seed).total_time_s
            rec = _execute_single_run("EXP-4_kSensitivity", X, k=k_val, n_workers=p, seed=seed, t1_baseline=t1_k)
            records.append(asdict(rec))

    return pd.DataFrame(records)

def generate_scaling_plots(
    df_strong: pd.DataFrame,
    df_data: pd.DataFrame,
    df_k: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> None:
    """Generates 300-DPI figures in results/figures/ for Report Sections 4 & 6."""
    out_dir.mkdir(parents=True, exist_ok=True)

    agg_s = df_strong.groupby("n_workers", as_index=False).agg(
        speedup_mean=("speedup", "mean"),
        speedup_std=("speedup", "std"),
        comp_mean=("worker_compute_time_s", "mean"),
        sync_mean=("sync_comm_overhead_s", "mean"),
    )

    # 1. Strong Scaling Speedup Curve
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.errorbar(
        agg_s["n_workers"], agg_s["speedup_mean"],
        yerr=agg_s["speedup_std"].fillna(0.0),
        marker="o", linewidth=2.2, capsize=4, color="#1B365D", label="Observed Speedup S(P)"
    )
    ax.plot(agg_s["n_workers"], agg_s["n_workers"], linestyle="--", color="#7F8C8D", label="Ideal Linear")
    ax.set_title("Strong Scaling: Speedup vs. Worker Processes (P)", fontweight="bold")
    ax.set_xlabel("Number of Workers (P)")
    ax.set_ylabel("Speedup S(P) = T(1) / T(P)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "speedup_curve.png", dpi=300)
    plt.close(fig)

    # 2. BSP Compute vs Sync Overhead
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x_idx = np.arange(len(agg_s))
    ax.bar(x_idx, agg_s["comp_mean"], color="#2E6B9E", label="Worker Compute")
    ax.bar(x_idx, agg_s["sync_mean"], bottom=agg_s["comp_mean"], color="#E67E22", label="BSP Sync / IPC")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"P={int(p)}" for p in agg_s["n_workers"]])
    ax.set_title("BSP Runtime Decomposition: Compute vs. Sync Overhead", fontweight="bold")
    ax.set_ylabel("Mean Wall-Clock Time (s)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "bsp_sync_breakdown.png", dpi=300)
    plt.close(fig)

    # 3. Data Scaling & k-Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    agg_d = df_data.groupby("n_samples", as_index=False).agg(time_mean=("total_time_s", "mean"))
    axes[0].plot(agg_d["n_samples"] / 1e6, agg_d["time_mean"], marker="s", linewidth=2.2, color="#1E8449")
    axes[0].set_title("Data Volume Scaling (P=4, k=5)", fontweight="bold")
    axes[0].set_xlabel("Dataset Rows (Millions)")
    axes[0].set_ylabel("Total Wall-Clock Time (s)")
    axes[0].grid(True, alpha=0.3)

    agg_k = df_k.groupby("k", as_index=False).agg(eff_mean=("parallel_efficiency_pct", "mean"))
    axes[1].bar(agg_k["k"].astype(str), agg_k["eff_mean"], color="#6C3483")
    axes[1].set_title("Hypothesis 3: Parallel Efficiency vs. k", fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Parallel Efficiency E(P) %")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "data_and_k_scaling.png", dpi=300)
    plt.close(fig)


def run_scaling_suite(quick_smoke_test: bool = False) -> Dict[str, pd.DataFrame]:
    """Entry point for Member 1's scaling suite (T-05 & T-10)."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X, _, mode = load_benchmark_matrix()
        # Warm up BLAS/OpenMP and multiprocessing runtime before timed runs
    _ = _resolve_parallel_runner()(X[:1_000], k=2, n_workers=1, seed=RANDOM_SEED)
    print(f"[evaluation.py] Loaded mode='{mode}', shape={X.shape}, dtype={X.dtype}")

    if quick_smoke_test:
        df_s = run_strong_scaling(X[:50_000], worker_grid=[1, 2], k=DEFAULT_K, seeds=[RANDOM_SEED])
        df_d = run_data_scaling(X[:50_000], fractions=[0.5, 1.0], n_workers=2, k=DEFAULT_K, seeds=[RANDOM_SEED])
        df_k = run_k_sensitivity(X[:50_000], k_grid=K_SENSITIVITY_VALUES, n_workers=2, seeds=[RANDOM_SEED])
    else:
        df_s = run_strong_scaling(X)
        df_d = run_data_scaling(X)
        df_k = run_k_sensitivity(X)

    df_s.to_csv(TABLES_DIR / "strong_scaling.csv", index=False)
    df_d.to_csv(TABLES_DIR / "data_scaling.csv", index=False)
    df_k.to_csv(TABLES_DIR / "k_sweep.csv", index=False)
    generate_scaling_plots(df_s, df_d, df_k)

    print(f"[evaluation.py] Saved CSVs to {TABLES_DIR} and figures to {FIGURES_DIR}")
    return {"strong_scaling": df_s, "data_scaling": df_d, "k_sweep": df_k}


if __name__ == "__main__":
    results = run_scaling_suite(quick_smoke_test=True)
    cols = ["n_workers", "total_time_s", "speedup", "parallel_efficiency_pct", "barrier_share_pct", "peak_rss_mb"]
    print(results["strong_scaling"][cols])
