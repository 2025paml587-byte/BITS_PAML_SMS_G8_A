"""
src/parallel_kmeans.py — Zero-Copy Shared-Memory K-Means|| & Distributed Lloyd's
Owner: Member 3 — SOURAV KUMAR (2025paml606)

Implements Group 8's Assignment 1 architecture from scratch using Python
multiprocessing.shared_memory and vectorized NumPy:
  1. Parallel K-Means|| initialization (Bahmani et al., r=5 rounds, l=2k=10)
     with weighted k-means++ driver-side reduction.
  2. Distributed Map-Combine-Reduce-Broadcast Lloyd's iterations across P workers
     with Bulk Synchronous Parallel (BSP) barriers and byte-level IPC accounting.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import math
from multiprocessing import Pool, shared_memory
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    CHUNK_ROWS,
    CONVERGENCE_TOL,
    DEFAULT_K,
    DTYPE,
    KMEANS_PARALLEL_ROUNDS,
    MAX_LLOYD_ITERS,
    RANDOM_SEED,
)

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None

# ------------------------------------------------------------------------------
# Worker-local process globals (attached once per worker via Pool initializer)
# ------------------------------------------------------------------------------
_WORKER_SHM: Optional[shared_memory.SharedMemory] = None
_WORKER_X: Optional[np.ndarray] = None
_WORKER_THREAD_CTX: Any = None


def _cleanup_worker_shm() -> None:
    """Releases worker SharedMemory handle and threadpool limiter on process exit."""
    global _WORKER_SHM, _WORKER_X, _WORKER_THREAD_CTX
    _WORKER_X = None
    if _WORKER_SHM is not None:
        try:
            _WORKER_SHM.close()
        except Exception:
            pass
        _WORKER_SHM = None
    if _WORKER_THREAD_CTX is not None:
        try:
            _WORKER_THREAD_CTX.unregister()
        except Exception:
            pass
        _WORKER_THREAD_CTX = None


def _init_worker(shm_name: str, shape: Tuple[int, int], dtype_str: str) -> None:
    """Attaches a zero-copy NumPy view to the driver's SharedMemory segment."""
    global _WORKER_SHM, _WORKER_X, _WORKER_THREAD_CTX
    _cleanup_worker_shm()
    if threadpool_limits is not None:
        # Cap BLAS/OpenMP threads per worker to avoid P x cores oversubscription.
        _WORKER_THREAD_CTX = threadpool_limits(limits=1)
    _WORKER_SHM = shared_memory.SharedMemory(name=shm_name)
    _WORKER_X = np.ndarray(shape, dtype=np.dtype(dtype_str), buffer=_WORKER_SHM.buf)
    atexit.register(_cleanup_worker_shm)


# ------------------------------------------------------------------------------
# Vectorized Cache-Bounded Distance Kernel
# ------------------------------------------------------------------------------
def _min_sq_dist_chunked(
    X_shard: np.ndarray,
    centers: np.ndarray,
    chunk_size: int = CHUNK_ROWS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes nearest center index and minimum squared Euclidean distance in chunks.

    Uses ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x @ c^T in float64 per chunk so
    temporary (chunk_size, k) matrices stay within L3 cache without float32 cancellation.
    """
    n_local = X_shard.shape[0]
    labels = np.empty(n_local, dtype=np.int32)
    min_dists = np.empty(n_local, dtype=np.float64)

    centers_f64 = np.ascontiguousarray(centers, dtype=np.float64)
    c_norm_sq = np.sum(centers_f64 * centers_f64, axis=1)

    for start in range(0, n_local, chunk_size):
        end = min(start + chunk_size, n_local)
        xb = X_shard[start:end].astype(np.float64, copy=False)
        x_norm_sq = np.sum(xb * xb, axis=1, keepdims=True)
        dists = x_norm_sq + c_norm_sq[None, :] - 2.0 * (xb @ centers_f64.T)
        np.maximum(dists, 0.0, out=dists)
        idx = np.argmin(dists, axis=1)
        labels[start:end] = idx
        min_dists[start:end] = dists[np.arange(end - start), idx]

    return labels, min_dists


# ------------------------------------------------------------------------------
# Worker Map / Combine Callables
# ------------------------------------------------------------------------------
def _worker_kmeans_parallel_cost(args: Tuple[int, int, np.ndarray, int]) -> Tuple[float, float]:
    """K-Means|| Stage 1a: computes local shard cost psi_i = sum D^2(x, C)."""
    start, end, centers, chunk_size = args
    t0 = time.perf_counter()
    _, min_dists = _min_sq_dist_chunked(_WORKER_X[start:end], centers, chunk_size=chunk_size)
    psi_i = float(np.sum(min_dists))
    return psi_i, time.perf_counter() - t0


def _worker_kmeans_parallel_sample(
    args: Tuple[int, int, np.ndarray, int, float, int, int],
) -> Tuple[np.ndarray, float]:
    """K-Means|| Stage 1c: samples local points with p(x) = min(1, l * D^2(x) / psi)."""
    start, end, centers, oversample_l, global_psi, seed, chunk_size = args
    t0 = time.perf_counter()
    if global_psi <= 0.0:
        return np.empty((0, _WORKER_X.shape[1]), dtype=np.float64), time.perf_counter() - t0

    X_shard = _WORKER_X[start:end]
    _, min_dists = _min_sq_dist_chunked(X_shard, centers, chunk_size=chunk_size)
    probs = np.minimum(1.0, (oversample_l * min_dists) / global_psi)
    rng = np.random.default_rng(seed)
    mask = rng.random(X_shard.shape[0]) < probs
    sampled = X_shard[mask].astype(np.float64)
    return sampled, time.perf_counter() - t0


def _worker_kmeans_parallel_weights(
    args: Tuple[int, int, np.ndarray, int],
) -> Tuple[np.ndarray, float]:
    """K-Means|| Stage 2a: counts local shard points nearest to each candidate in C."""
    start, end, candidates, chunk_size = args
    t0 = time.perf_counter()
    labels, _ = _min_sq_dist_chunked(_WORKER_X[start:end], candidates, chunk_size=chunk_size)
    weights = np.bincount(labels, minlength=candidates.shape[0]).astype(np.int64)
    return weights, time.perf_counter() - t0


def _worker_lloyd_map_combine(
    args: Tuple[int, int, np.ndarray, int],
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Distributed Lloyd's Map + Local Combiner step.

    Returns compact local sufficient statistics (S_{i,c}, N_{i,c}, local_inertia, compute_s)
    so workers never ship per-row assignments back to the driver.
    """
    start, end, centroids, chunk_size = args
    t0 = time.perf_counter()
    k, d = centroids.shape
    X_shard = _WORKER_X[start:end]
    labels, min_dists = _min_sq_dist_chunked(X_shard, centroids, chunk_size=chunk_size)

    local_counts = np.bincount(labels, minlength=k).astype(np.int64)
    local_sums = np.zeros((k, d), dtype=np.float64)
    for j in range(d):
        local_sums[:, j] = np.bincount(
            labels,
            weights=X_shard[:, j].astype(np.float64, copy=False),
            minlength=k,
        )
    local_inertia = float(np.sum(min_dists))
    return local_sums, local_counts, local_inertia, time.perf_counter() - t0


def _worker_predict_shard(args: Tuple[int, int, np.ndarray, int]) -> np.ndarray:
    """Predicts nearest cluster labels for a local shared-memory slice."""
    start, end, centroids, chunk_size = args
    labels, _ = _min_sq_dist_chunked(_WORKER_X[start:end], centroids, chunk_size=chunk_size)
    return labels


# ------------------------------------------------------------------------------
# Pure-NumPy Weighted K-Means++ Reduction (Driver-Side K-Means|| Stage 2b)
# ------------------------------------------------------------------------------
def _weighted_kmeans_pp_reduce(
    candidates: np.ndarray,
    weights: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
    max_refine_iters: int = 50,
    n_init: int = 10,
) -> np.ndarray:
    """Reduces weighted K-Means|| candidate pool C to k centroids via weighted k-means++.

    Runs `n_init` restarts on the small candidate pool (negligible <2 ms cost on ~50 points)
    and selects the initial centroids minimizing weighted candidate SSE.
    """
    n_cand, _ = candidates.shape
    w = weights.astype(np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        w = np.ones(n_cand, dtype=np.float64)
        w_sum = float(n_cand)

    probs0 = w / w_sum
    best_centers: Optional[np.ndarray] = None
    best_sse = math.inf

    for _ in range(max(1, n_init)):
        # Weighted D^2 seeding on candidate pool
        chosen = np.empty(n_clusters, dtype=np.int64)
        chosen[0] = int(rng.choice(n_cand, p=probs0))
        closest_sq = np.sum((candidates - candidates[chosen[0]]) ** 2, axis=1)

        for c_idx in range(1, n_clusters):
            weighted_d2 = w * closest_sq
            total_wd2 = float(np.sum(weighted_d2))
            if total_wd2 <= 0.0:
                next_idx = int(rng.choice(n_cand, p=probs0))
            else:
                next_idx = int(rng.choice(n_cand, p=weighted_d2 / total_wd2))
            chosen[c_idx] = next_idx
            new_sq = np.sum((candidates - candidates[next_idx]) ** 2, axis=1)
            closest_sq = np.minimum(closest_sq, new_sq)

        centers = candidates[chosen].copy()

        # Weighted Lloyd's refinement on the small candidate pool
        for _ in range(max_refine_iters):
            labels, min_sq = _min_sq_dist_chunked(candidates, centers, chunk_size=max(1, n_cand))
            new_centers = centers.copy()
            for c in range(n_clusters):
                mask = labels == c
                if np.any(mask):
                    w_c = w[mask]
                    w_c_sum = float(np.sum(w_c))
                    if w_c_sum > 0.0:
                        new_centers[c] = (w_c[:, None] * candidates[mask]).sum(axis=0) / w_c_sum
            if float(np.linalg.norm(new_centers - centers)) < 1e-8:
                centers = new_centers
                break
            centers = new_centers

        _, final_min_sq = _min_sq_dist_chunked(candidates, centers, chunk_size=max(1, n_cand))
        weighted_sse = float(np.sum(w * final_min_sq))
        if weighted_sse < best_sse:
            best_sse = weighted_sse
            best_centers = centers

    return best_centers if best_centers is not None else candidates[:n_clusters].copy()


# ------------------------------------------------------------------------------
# Public Result Dataclass & ParallelKMeans Estimator
# ------------------------------------------------------------------------------
@dataclass
class ParallelKMeansResult:
    """Telemetry and clustering outputs returned by ParallelKMeans.fit()."""

    centroids: np.ndarray
    inertia: float
    n_iter: int
    init_time_s: float
    lloyd_time_s: float
    total_time_s: float
    worker_compute_time_s: float
    sync_comm_overhead_s: float
    inertia_history: List[float] = field(default_factory=list)
    iter_times_s: List[float] = field(default_factory=list)
    candidate_pool_size: int = 0
    comm_bytes_init: int = 0
    comm_bytes_lloyd: int = 0
    comm_bytes_total: int = 0
    shared_memory_mb: float = 0.0
    labels: Optional[np.ndarray] = None


class ParallelKMeans:
    """Distributed K-Means|| + Map-Combine-Reduce Lloyd's over SharedMemory."""

    def __init__(
        self,
        n_clusters: int = DEFAULT_K,
        n_workers: int = 4,
        init_method: str = "kmeans||",
        oversample_factor: Optional[int] = None,
        init_rounds: int = KMEANS_PARALLEL_ROUNDS,
        max_iter: int = MAX_LLOYD_ITERS,
        tol: float = CONVERGENCE_TOL,
        chunk_rows: int = CHUNK_ROWS,
        random_state: int = RANDOM_SEED,
        compute_labels: bool = False,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1.")
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1.")
        if init_method not in ("kmeans||", "random"):
            raise ValueError(f"Unsupported init_method='{init_method}'. Use 'kmeans||' or 'random'.")
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be >= 1.")

        self.n_clusters = int(n_clusters)
        self.n_workers = int(n_workers)
        self.init_method = init_method
        self.oversample_factor = (
            int(oversample_factor) if oversample_factor is not None else 2 * self.n_clusters
        )
        self.init_rounds = int(init_rounds)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.chunk_rows = int(chunk_rows)
        self.random_state = int(random_state)
        self.compute_labels = bool(compute_labels)
        self.cluster_centers_: Optional[np.ndarray] = None

    def _build_shards(self, n_rows: int) -> List[Tuple[int, int]]:
        """Builds contiguous horizontal [start, end) row partitions for P workers."""
        eff_workers = min(self.n_workers, n_rows)
        edges = np.linspace(0, n_rows, eff_workers + 1, dtype=np.int64)
        return [(int(edges[i]), int(edges[i + 1])) for i in range(eff_workers) if edges[i] < edges[i + 1]]

    def _init_kmeans_parallel(
        self,
        pool: Pool,
        X_view: np.ndarray,
        shards: List[Tuple[int, int]],
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, float, int, int]:
        """Runs r parallel oversampling rounds + driver weighted k-means++ reduction."""
        worker_comp = 0.0
        comm_bytes = 0
        p_eff = len(shards)

        # Stage 0: Pick 1 uniform random initial center
        first_idx = int(rng.integers(0, X_view.shape[0]))
        C = X_view[first_idx : first_idx + 1].astype(np.float64).copy()

        # Stage 1: r parallel oversampling rounds
        for _ in range(self.init_rounds):
            # Broadcast C to P workers; receive scalar psi_i (8 bytes each)
            comm_bytes += p_eff * C.nbytes
            cost_res = pool.map(
                _worker_kmeans_parallel_cost,
                [(s, e, C, self.chunk_rows) for s, e in shards],
            )
            comm_bytes += p_eff * 8
            psi = sum(res[0] for res in cost_res)
            worker_comp += max(res[1] for res in cost_res)

            if psi <= 0.0:
                break

            # Broadcast C + scalar params; receive sampled candidate vectors
            comm_bytes += p_eff * (C.nbytes + 16)
            sample_args = [
                (s, e, C, self.oversample_factor, psi, int(rng.integers(0, 1_000_000_000)), self.chunk_rows)
                for s, e in shards
            ]
            samp_res = pool.map(_worker_kmeans_parallel_sample, sample_args)
            worker_comp += max(res[1] for res in samp_res)
            new_cands = [res[0] for res in samp_res if res[0].shape[0] > 0]
            comm_bytes += sum(arr.nbytes for arr in new_cands)

            if new_cands:
                C = np.vstack([C] + new_cands)

        # Deduplicate identical candidates (e.g., identical discrete points) before weighting
        C = np.unique(C, axis=0)

        # Stage 2: Aggregate weights across workers and reduce to k centroids
        comm_bytes += p_eff * C.nbytes
        weight_res = pool.map(
            _worker_kmeans_parallel_weights,
            [(s, e, C, self.chunk_rows) for s, e in shards],
        )
        comm_bytes += p_eff * C.shape[0] * 8
        worker_comp += max(res[1] for res in weight_res)
        weights = np.sum([res[0] for res in weight_res], axis=0)

        valid = weights > 0
        C_valid = C[valid]
        w_valid = weights[valid]

        if C_valid.shape[0] < self.n_clusters:
            needed = self.n_clusters - C_valid.shape[0]
            extra_idx = rng.choice(X_view.shape[0], size=needed, replace=False)
            extra = X_view[extra_idx].astype(np.float64)
            centers = np.vstack([C_valid, extra]) if C_valid.shape[0] > 0 else extra
            return centers, worker_comp, int(C.shape[0]), comm_bytes

        if C_valid.shape[0] == self.n_clusters:
            return C_valid.copy(), worker_comp, int(C.shape[0]), comm_bytes

        centers = _weighted_kmeans_pp_reduce(C_valid, w_valid, self.n_clusters, rng)
        return centers, worker_comp, int(C.shape[0]), comm_bytes

    def _run_on_shm(
        self,
        shm_name: str,
        shape: Tuple[int, int],
        dtype: np.dtype,
        X_view: np.ndarray,
        t_total_start: float,
    ) -> ParallelKMeansResult:
        """Executes initialization and BSP Lloyd's loop on an already-mapped SharedMemory buffer."""
        n_rows, d = shape
        if n_rows < self.n_clusters:
            raise ValueError(f"n_samples ({n_rows}) must be >= n_clusters ({self.n_clusters}).")

        rng = np.random.default_rng(self.random_state)
        shards = self._build_shards(n_rows)
        p_eff = len(shards)

        worker_compute_acc = 0.0
        inertia_history: List[float] = []
        iter_times_s: List[float] = []
        pool_size = 0
        comm_bytes_init = 0
        comm_bytes_lloyd = 0

        with Pool(
            processes=p_eff,
            initializer=_init_worker,
            initargs=(shm_name, shape, str(dtype)),
        ) as pool:
            # Phase A: Initialization
            t_init_start = time.perf_counter()
            if self.init_method == "kmeans||":
                centroids, init_comp, pool_size, comm_bytes_init = self._init_kmeans_parallel(
                    pool, X_view, shards, rng
                )
                worker_compute_acc += init_comp
            else:
                idx = rng.choice(n_rows, size=self.n_clusters, replace=False)
                centroids = X_view[idx].astype(np.float64).copy()
                pool_size = self.n_clusters
            init_time_s = time.perf_counter() - t_init_start

            # Phase B: Distributed Lloyd's Map-Combine-Reduce-Broadcast Loop
            t_lloyd_start = time.perf_counter()
            prev_inertia = math.inf
            final_inertia = math.inf
            n_iter = 0

            bcast_bytes_per_iter = p_eff * self.n_clusters * d * 8
            # Worker -> Driver: S_{i,c} (k*d*8) + N_{i,c} (k*8) + inertia_i (8)
            reduce_bytes_per_iter = p_eff * (self.n_clusters * d * 8 + self.n_clusters * 8 + 8)

            for it in range(1, self.max_iter + 1):
                t_it_start = time.perf_counter()
                n_iter = it

                comm_bytes_lloyd += bcast_bytes_per_iter + reduce_bytes_per_iter
                map_res = pool.map(
                    _worker_lloyd_map_combine,
                    [(s, e, centroids, self.chunk_rows) for s, e in shards],
                )

                global_sums = np.sum([r[0] for r in map_res], axis=0)
                global_counts = np.sum([r[1] for r in map_res], axis=0)
                final_inertia = float(sum(r[2] for r in map_res))
                # Bottleneck worker compute time per BSP round (straggler bound)
                worker_compute_acc += max(r[3] for r in map_res)
                inertia_history.append(final_inertia)

                new_centroids = centroids.copy()
                for c in range(self.n_clusters):
                    if global_counts[c] > 0:
                        new_centroids[c] = global_sums[c] / global_counts[c]
                    else:
                        new_centroids[c] = X_view[int(rng.integers(0, n_rows))].astype(np.float64)

                shift = float(np.linalg.norm(new_centroids - centroids))
                centroids = new_centroids
                iter_times_s.append(time.perf_counter() - t_it_start)

                converged = False
                if math.isfinite(prev_inertia):
                    rel_improv = abs(prev_inertia - final_inertia) / max(abs(prev_inertia), 1e-12)
                    if rel_improv < self.tol or shift < 1e-6:
                        converged = True
                elif shift < 1e-6:
                    converged = True

                if converged:
                    break
                prev_inertia = final_inertia

            lloyd_time_s = time.perf_counter() - t_lloyd_start

            labels: Optional[np.ndarray] = None
            if self.compute_labels:
                label_shards = pool.map(
                    _worker_predict_shard,
                    [(s, e, centroids, self.chunk_rows) for s, e in shards],
                )
                labels = np.concatenate(label_shards)

        self.cluster_centers_ = centroids
        total_time_s = time.perf_counter() - t_total_start
        sync_comm_overhead_s = max(0.0, (init_time_s + lloyd_time_s) - worker_compute_acc)

        return ParallelKMeansResult(
            centroids=centroids,
            inertia=final_inertia,
            n_iter=n_iter,
            init_time_s=init_time_s,
            lloyd_time_s=lloyd_time_s,
            total_time_s=total_time_s,
            worker_compute_time_s=worker_compute_acc,
            sync_comm_overhead_s=sync_comm_overhead_s,
            inertia_history=inertia_history,
            iter_times_s=iter_times_s,
            candidate_pool_size=pool_size,
            comm_bytes_init=comm_bytes_init,
            comm_bytes_lloyd=comm_bytes_lloyd,
            comm_bytes_total=comm_bytes_init + comm_bytes_lloyd,
            shared_memory_mb=round(X_view.nbytes / (1024 ** 2), 4),
            labels=labels,
        )

    def fit(self, X: np.ndarray) -> ParallelKMeansResult:
        """Copies X into SharedMemory once and fits ParallelKMeans across P workers."""
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError("X must be a 2D matrix with at least one feature.")
        X_contig = np.ascontiguousarray(X, dtype=DTYPE)

        t_total_start = time.perf_counter()
        shm = shared_memory.SharedMemory(create=True, size=X_contig.nbytes)
        try:
            shm_arr = np.ndarray(X_contig.shape, dtype=X_contig.dtype, buffer=shm.buf)
            np.copyto(shm_arr, X_contig)
            return self._run_on_shm(
                shm_name=shm.name,
                shape=X_contig.shape,
                dtype=X_contig.dtype,
                X_view=shm_arr,
                t_total_start=t_total_start,
            )
        finally:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def fit_from_shm(
        self,
        X_shm_name: str,
        shape: Tuple[int, int],
        dtype: Any = DTYPE,
    ) -> ParallelKMeansResult:
        """Attaches to an existing SharedMemory array without copying on driver or workers."""
        t_total_start = time.perf_counter()
        np_dtype = np.dtype(dtype)
        shm = shared_memory.SharedMemory(name=X_shm_name)
        try:
            X_view = np.ndarray(shape, dtype=np_dtype, buffer=shm.buf)
            return self._run_on_shm(
                shm_name=X_shm_name,
                shape=shape,
                dtype=np_dtype,
                X_view=X_view,
                t_total_start=t_total_start,
            )
        finally:
            shm.close()

    def predict(self, X: np.ndarray, centroids: Optional[np.ndarray] = None) -> np.ndarray:
        """Assigns each row of X to its nearest centroid in cache-friendly chunks."""
        centers = centroids if centroids is not None else self.cluster_centers_
        if centers is None:
            raise RuntimeError("Model has not been fitted and no centroids were provided.")
        X_contig = np.ascontiguousarray(X, dtype=DTYPE)
        labels, _ = _min_sq_dist_chunked(X_contig, centers, chunk_size=self.chunk_rows)
        return labels


def fit_parallel_kmeans(
    X_shm_name: str,
    shape: Tuple[int, int],
    k: int = DEFAULT_K,
    n_workers: int = 4,
    init: str = "kmeans||",
    max_iter: int = MAX_LLOYD_ITERS,
    tol: float = CONVERGENCE_TOL,
    random_state: int = RANDOM_SEED,
    dtype: Any = DTYPE,
) -> Dict[str, Any]:
    """Role-Matrix contract wrapper attaching zero-copy to an existing SharedMemory buffer."""
    model = ParallelKMeans(
        n_clusters=k,
        n_workers=n_workers,
        init_method=init,
        oversample_factor=2 * k,
        init_rounds=KMEANS_PARALLEL_ROUNDS,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
        compute_labels=True,
    )
    res = model.fit_from_shm(X_shm_name=X_shm_name, shape=shape, dtype=dtype)
    return {
        "centroids": res.centroids,
        "labels": res.labels,
        "inertia": res.inertia,
        "init_time": res.init_time_s,
        "iter_times": res.iter_times_s,
        "n_iters": res.n_iter,
        "worker_compute_time_s": res.worker_compute_time_s,
        "sync_comm_overhead_s": res.sync_comm_overhead_s,
        "comm_bytes_total": res.comm_bytes_total,
        "total_time_s": res.total_time_s,
    }

