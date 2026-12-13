"""
tests/test_parallel_kmeans.py — Unit & Equivalence Tests for Member 3 (src/parallel_kmeans.py)
Validates SharedMemory zero-copy lifecycle, Distributed Lloyd's mathematical parity across P,
K-Means|| quality vs scikit-learn, byte-level comm accounting, and evaluation.py integration.
"""

from multiprocessing import shared_memory
import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from config import DTYPE, FEATURE_DIM
from src.parallel_kmeans import ParallelKMeans, fit_parallel_kmeans


def test_lloyd_exact_mathematical_parity_across_workers():
    """Random init with fixed seed must yield identical Lloyd centroids & inertia for P=1, 2, 4."""
    X, _ = make_blobs(n_samples=2_000, n_features=FEATURE_DIM, centers=5, random_state=42)
    X = X.astype(DTYPE)

    res_p1 = ParallelKMeans(
        n_clusters=5, n_workers=1, init_method="random", chunk_rows=300, random_state=42, compute_labels=True
    ).fit(X)
    res_p2 = ParallelKMeans(
        n_clusters=5, n_workers=2, init_method="random", chunk_rows=300, random_state=42, compute_labels=True
    ).fit(X)
    res_p4 = ParallelKMeans(
        n_clusters=5, n_workers=4, init_method="random", chunk_rows=300, random_state=42, compute_labels=True
    ).fit(X)

    assert res_p1.n_iter == res_p2.n_iter == res_p4.n_iter
    np.testing.assert_allclose(res_p1.centroids, res_p2.centroids, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_p1.centroids, res_p4.centroids, rtol=1e-6, atol=1e-6)
    assert res_p1.inertia == pytest.approx(res_p4.inertia, rel=1e-6)
    np.testing.assert_array_equal(res_p1.labels, res_p4.labels)


def test_kmeans_parallel_matches_sklearn_quality():
    """Parallel K-Means|| + Distributed Lloyd's must match scikit-learn KMeans++ (ARI > 0.99)."""
    X, _ = make_blobs(
        n_samples=6_000, n_features=FEATURE_DIM, centers=5, cluster_std=0.8, random_state=42
    )
    X = X.astype(DTYPE)

    sk = KMeans(n_clusters=5, init="k-means++", n_init=3, random_state=42).fit(X)
    pkm = ParallelKMeans(
        n_clusters=5, n_workers=4, init_method="kmeans||", init_rounds=5, oversample_factor=10,
        chunk_rows=1_000, random_state=42, compute_labels=True
    )
    res = pkm.fit(X)

    assert res.candidate_pool_size >= 5
    assert res.inertia <= sk.inertia_ * 1.05
    assert adjusted_rand_score(sk.labels_, res.labels) > 0.99
    np.testing.assert_array_equal(pkm.predict(X), res.labels)


def test_fit_from_shm_and_role_matrix_wrapper():
    """Role-matrix fit_parallel_kmeans() attaches zero-copy to existing SharedMemory without altering data."""
    X, _ = make_blobs(n_samples=1_500, n_features=FEATURE_DIM, centers=5, random_state=7)
    X = np.ascontiguousarray(X, dtype=DTYPE)
    X_copy = X.copy()

    shm = shared_memory.SharedMemory(create=True, size=X.nbytes)
    try:
        shm_arr = np.ndarray(X.shape, dtype=X.dtype, buffer=shm.buf)
        np.copyto(shm_arr, X)

        out = fit_parallel_kmeans(
            X_shm_name=shm.name, shape=X.shape, k=5, n_workers=2, init="kmeans||", random_state=7
        )
        assert out["centroids"].shape == (5, FEATURE_DIM)
        assert out["labels"].shape == (X.shape[0],)
        assert out["n_iters"] >= 1
        assert out["inertia"] > 0.0
        assert out["comm_bytes_total"] > 0
        assert len(out["iter_times"]) == out["n_iters"]
        np.testing.assert_array_equal(shm_arr, X_copy)
    finally:
        shm.close()
        shm.unlink()


def test_comm_bytes_and_telemetry_accounting():
    """Exact communication byte accounting matches Map-Combine-Reduce + Broadcast formula."""
    n, d, k, p = 800, FEATURE_DIM, 5, 2
    X, _ = make_blobs(n_samples=n, n_features=d, centers=k, random_state=99)
    X = X.astype(DTYPE)

    res = ParallelKMeans(
        n_clusters=k, n_workers=p, init_method="kmeans||", random_state=99
    ).fit(X)

    expected_per_iter = p * (k * d * 8) + p * (k * d * 8 + k * 8 + 8)
    assert res.comm_bytes_lloyd == res.n_iter * expected_per_iter
    assert res.comm_bytes_init > 0
    assert res.comm_bytes_total == res.comm_bytes_init + res.comm_bytes_lloyd
    assert res.shared_memory_mb == pytest.approx(X.nbytes / (1024 ** 2), rel=1e-2)
    assert res.total_time_s >= res.lloyd_time_s >= 0.0


def test_input_validation():
    X = np.zeros((10, FEATURE_DIM), dtype=DTYPE)
    with pytest.raises(ValueError, match="n_clusters"):
        ParallelKMeans(n_clusters=0)
    with pytest.raises(ValueError, match="n_workers"):
        ParallelKMeans(n_workers=0)
    with pytest.raises(ValueError, match="init_method"):
        ParallelKMeans(init_method="unknown")
    with pytest.raises(ValueError, match="n_samples"):
        ParallelKMeans(n_clusters=20, n_workers=2).fit(X)

