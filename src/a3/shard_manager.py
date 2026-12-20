"""
Dataset Parity, Deterministic Weak-Scaling Slicing, & Balanced Shard Audit
for Assignment 3 (Role A — Data & Pipeline Lead).
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
from config import (
ALL_FEATURE_NAMES,
DTYPE,
EXPECTED_ROWS,
FEATURE_DIM,
NUMERIC_COLS,
PROCESSED_FRAUD_NPY,
PROCESSED_X_NPY,
RANDOM_SEED,
)

# Load preprocessed PaySim feature matrix and fraud labels from data/
def load_processed_paysim(mmap_mode: Optional[str] = "r") -> Tuple[np.ndarray, np.ndarray]:
    """Load preprocessed PaySim feature matrix and fraud labels from data/."""
    if not PROCESSED_X_NPY.exists() or not PROCESSED_FRAUD_NPY.exists():
        raise FileNotFoundError(
            f"Preprocessed PaySim files not found at {PROCESSED_X_NPY}. "
            "Run python -m src.data_pipeline first."
            )
    X = np.load(PROCESSED_X_NPY, mmap_mode=mmap_mode)
    y_fraud = np.load(PROCESSED_FRAUD_NPY, mmap_mode=mmap_mode)
    return X, y_fraud

# Verify PaySim schema, dtype, finiteness, and strict label separation.
def verify_base_dataset(
        X: Optional[np.ndarray] = None,
        y_fraud: Optional[np.ndarray] = None,
        expected_rows: int = EXPECTED_ROWS,
        expected_dim: int = FEATURE_DIM,
        ) -> Dict[str, object]:
    """
    Verify PaySim schema, dtype, finiteness, and strict label separation.
    Returns an audit dictionary for logging to results/tables/a3/.
    """
    if X is None or y_fraud is None:
        X, y_fraud = load_processed_paysim(mmap_mode="r")
    assert X.shape == (expected_rows, expected_dim), (
        f"X shape {X.shape} != expected {(expected_rows, expected_dim)}"
        )
    assert X.dtype == np.dtype(DTYPE), f"X dtype {X.dtype} != expected {np.dtype(DTYPE)}"
    assert y_fraud.shape == (expected_rows,), (
        f"y_fraud shape {y_fraud.shape} != expected {(expected_rows,)}"
        )
    assert y_fraud.dtype in (np.dtype(np.int8), np.dtype(np.uint8)), (
                f"y_fraud dtype {y_fraud.dtype} != expected int8 or uint8"
                )
    unique_labels = set(np.unique(y_fraud).tolist())
    assert unique_labels.issubset({0, 1}), f"Unexpected y_fraud values: {unique_labels}"
    assert np.isfinite(X).all(), "X contains NaN or Inf values"
    fraud_rate_pct = float(np.mean(y_fraud) * 100.0)
    mem_mib = float(X.nbytes / (1024 ** 2))
    return {
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "dtype": str(X.dtype),
        "memory_mib": round(mem_mib, 2),
        "fraud_count": int(np.sum(y_fraud)),
        "fraud_rate_pct": round(fraud_rate_pct, 4),
        "schema_valid": True,
        }

# Generate a deterministic, shuffled slice of the dataset for weak scaling experiments.
def get_weak_scaling_slice(
        X: np.ndarray,
        y_fraud: Optional[np.ndarray] = None,
        n_workers: int = 1,
        base_workers: int = 4,
        seed: int = RANDOM_SEED,
        ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Return a deterministic, shuffled slice keeping per-worker load constant
    at N / base_workers rows (e.g., 1,590,655 rows/worker for base_workers=4):
    - P=1 -> 25% (1,590,655 rows)
    - P=2 -> 50% (3,181,310 rows)
    - P=4 -> 100% (6,362,620 rows)
    """
    if n_workers <= 0 or n_workers > base_workers:
        raise ValueError(f"n_workers must be in [1, {base_workers}], got {n_workers}")
    total_rows = X.shape[0]
    if n_workers == base_workers:
        return np.ascontiguousarray(X), (
            np.ascontiguousarray(y_fraud) if y_fraud is not None else None
            )
    target_rows = int(round(total_rows * (n_workers / base_workers)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(total_rows, size=target_rows, replace=False)
    idx.sort()  # Preserve cache-friendly sequential memory access
    X_slice = np.ascontiguousarray(X[idx])
    y_slice = np.ascontiguousarray(y_fraud[idx]) if y_fraud is not None else None
    return X_slice, y_slice

# Compute balanced worker shards for distributed processing.
def compute_worker_shards(
        total_rows: int,
        n_workers: int,
        max_allowed_skew_pct: float = 1.0,
        ) -> Tuple[List[Tuple[int, int]], float]:
    """
    Compute balanced [start, end) row index ranges for P workers in O(1) memory
    and verify that partition skew is strictly below max_allowed_skew_pct.
    """
    if n_workers <= 0:
        raise ValueError("n_workers must be a positive integer")
    if total_rows < n_workers:
        raise ValueError(f"total_rows ({total_rows}) must be >= n_workers ({n_workers})")
    base_size, remainder = divmod(total_rows, n_workers)
    shard_ranges: List[Tuple[int, int]] = []
    shard_sizes: List[int] = []
    start = 0
    for w in range(n_workers):
        size = base_size + (1 if w < remainder else 0)
        end = start + size
        shard_ranges.append((start, end))
        shard_sizes.append(size)
        start = end
    mean_rows = sum(shard_sizes) / n_workers
    skew_pct = ((max(shard_sizes) - min(shard_sizes)) / mean_rows) * 100.0
    assert skew_pct < max_allowed_skew_pct, (
        f"Partition skew {skew_pct:.4f}% exceeds threshold {max_allowed_skew_pct}%"
        )
    return shard_ranges, skew_pct

# Feature subset selection for EXP-05 (k, d) crossover sweep.
def get_feature_subset(X: np.ndarray, use_numeric_only: bool = True) -> np.ndarray:
    """
    Return feature subset for EXP-05 (k, d) crossover sweep:
    - use_numeric_only=True  -> d = 6 (step + 5 log1p monetary columns)
    - use_numeric_only=False -> d = 10 (all features including OHE types)
    """
    if use_numeric_only:
        feature_indices = [i for i, col in enumerate(ALL_FEATURE_NAMES) if col in NUMERIC_COLS]
    else:
        feature_indices = list(range(len(ALL_FEATURE_NAMES)))
    return np.ascontiguousarray(X[:, feature_indices])