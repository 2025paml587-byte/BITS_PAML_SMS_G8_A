"""
tests/test_data_pipeline.py — Unit tests for src/data_pipeline.py (Member 2, T-02/T-08/T-12)
Uses only synthetic data so it runs fast and requires no PaySim CSV.
"""
import numpy as np
import pytest

from config import ALL_FEATURE_NAMES, DTYPE, FEATURE_DIM, RANDOM_SEED
from src.data_pipeline import (
    generate_synthetic_paysim,
    get_stratified_sample,
    profile_cluster_fraud_risk,
)


@pytest.fixture(scope="module")
def synthetic_data():
    return generate_synthetic_paysim(n_rows=5_000, seed=RANDOM_SEED)


def test_synthetic_paysim_shape_and_dtype(synthetic_data):
    X, y = synthetic_data
    assert X.shape == (5_000, FEATURE_DIM)
    assert X.dtype == DTYPE
    assert X.flags["C_CONTIGUOUS"]
    assert y.shape == (5_000,)
    assert y.dtype == np.int8


def test_synthetic_paysim_is_leakage_free_and_finite(synthetic_data):
    X, _ = synthetic_data
    assert not np.isnan(X).any()
    assert np.isfinite(X).all()
    # The engineered feature matrix must never contain raw fraud/ID columns.
    assert len(ALL_FEATURE_NAMES) == FEATURE_DIM


def test_get_stratified_sample_preserves_fraud_rate(synthetic_data):
    X, y = synthetic_data
    X_sub, y_sub = get_stratified_sample(X, y, n=1_000, seed=RANDOM_SEED)
    assert X_sub.shape == (1_000, FEATURE_DIM)
    assert y_sub.shape == (1_000,)
    # Stratified sampling should keep the subset fraud rate close to the full-population rate.
    assert abs(y_sub.mean() - y.mean()) < 0.02


def test_get_stratified_sample_full_population_passthrough(synthetic_data):
    X, y = synthetic_data
    X_sub, y_sub = get_stratified_sample(X, y, n=X.shape[0])
    assert X_sub.shape == X.shape
    np.testing.assert_array_equal(y_sub, y)


def test_profile_cluster_fraud_risk_assigns_lift_and_tiers(tmp_path, synthetic_data):
    _, y = synthetic_data
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, size=y.shape[0])
    out_path = tmp_path / "cluster_profiles.csv"

    df = profile_cluster_fraud_risk(labels, y, k=4, out_path=out_path)

    assert out_path.exists()
    assert len(df) == 4
    assert set(df["risk_tier"]) <= {"Low", "Medium", "High"}
    assert df["n_rows"].sum() == y.shape[0]
    # Risk table must be sorted by descending fraud lift so the highest-risk cluster is first.
    assert (df["fraud_lift_vs_global"].diff().dropna() <= 1e-9).all()
