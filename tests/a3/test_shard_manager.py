import sys
from pathlib import Path
import numpy as np
import pytest

# Ensure repository root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DTYPE, FEATURE_DIM, RANDOM_SEED
from src.a3.shard_manager import (
    compute_worker_shards,
    get_feature_subset,
    get_weak_scaling_slice,
    verify_base_dataset,
)

def test_verify_base_dataset_synthetic():
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.standard_normal((1000, FEATURE_DIM)).astype(DTYPE)
    y = (rng.random(1000) < 0.01).astype(np.int8)
    audit = verify_base_dataset(X=X, y_fraud=y, expected_rows=1000, expected_dim=FEATURE_DIM)
    assert audit["schema_valid"] is True
    assert audit["n_rows"] == 1000
    assert audit["n_features"] == FEATURE_DIM

def test_weak_scaling_slice_proportions():
    rng = np.random.default_rng(RANDOM_SEED)
    X = rng.standard_normal((1000, FEATURE_DIM)).astype(DTYPE)
    y = np.zeros(1000, dtype=np.int8)

    X_p1, _ = get_weak_scaling_slice(X, y, n_workers=1, base_workers=4, seed=RANDOM_SEED)
    X_p2, _ = get_weak_scaling_slice(X, y, n_workers=2, base_workers=4, seed=RANDOM_SEED)
    X_p4, _ = get_weak_scaling_slice(X, y, n_workers=4, base_workers=4, seed=RANDOM_SEED)

    assert X_p1.shape == (250, FEATURE_DIM)
    assert X_p2.shape == (500, FEATURE_DIM)
    assert X_p4.shape == (1000, FEATURE_DIM)

def test_compute_worker_shards_low_skew():
    ranges, skew_pct = compute_worker_shards(total_rows=6_362_620, n_workers=8)
    assert len(ranges) == 8
    assert ranges[0][0] == 0
    assert ranges[-1][1] == 6_362_620
    assert skew_pct < 1.0

def test_feature_subset_dimensions():
    X = np.zeros((50, FEATURE_DIM), dtype=DTYPE)
    assert get_feature_subset(X, use_numeric_only=True).shape == (50, 6)
    assert get_feature_subset(X, use_numeric_only=False).shape == (50, 10)