import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from src import evaluation


def test_chunked_ari_matches_sklearn(monkeypatch):
    monkeypatch.setattr(evaluation, "CHUNK_ROWS", 4)
    left = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int32)
    right = np.array([2, 2, 0, 1, 1, 0, 0, 2], dtype=np.int32)
    assert evaluation.full_adjusted_rand_index(left, right, 3) == pytest.approx(adjusted_rand_score(left, right))
    assert evaluation.full_adjusted_rand_index(left, np.array([2, 0, 1])[left], 3) == 1.0


def test_quality_uses_final_centroids_and_profiles_fraud_post_hoc(monkeypatch):
    monkeypatch.setattr(evaluation, "CHUNK_ROWS", 2)
    X = np.array([[0], [1], [2], [8], [9], [10]], dtype=np.float32)
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    y = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
    centroids = np.array([[0], [8], [100]], dtype=np.float32)

    result = evaluation.evaluate_quality(X, labels, y, centroids=centroids, parallel_labels=1 - labels)

    assert result["inertia"] == 10.0
    assert result["ari_vs_parallel"] == 1.0
    assert result["silhouette_rows"] == 6
    assert result["silhouette_10k"] > 0.8
    assert result["fraud_lift_per_cluster"] == {0: 0, 1: 2, 2: 0}
    assert result["cluster_profile"][2]["n_rows"] == 0


def test_silhouette_sample_preserves_small_clusters():
    labels = np.repeat(np.arange(3), [1, 80, 19])
    sample = evaluation._silhouette_sample(labels, np.bincount(labels), size=10, seed=42)
    assert len(np.unique(sample)) == 10
    np.testing.assert_array_equal(np.bincount(labels[sample]), [1, 7, 2])
