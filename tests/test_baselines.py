import numpy as np
import pytest
from sklearn.datasets import make_blobs
from threadpoolctl import threadpool_info

from config import DTYPE, FEATURE_DIM
from src.baselines import KMeans, MiniBatchKMeans, run_baselines


def test_baselines_use_one_thread_and_return_full_split_inertia(tmp_path, monkeypatch):
    X, _ = make_blobs(n_samples=600, n_features=FEATURE_DIM, centers=5, random_state=42)
    path = tmp_path / "features.npy"
    np.save(path, X.astype(DTYPE))
    split = np.load(path, mmap_mode="r")

    def check_fit(original_fit):
        def fit(model, features):
            assert np.shares_memory(features, split)
            assert all(pool["num_threads"] == 1 for pool in threadpool_info())
            return original_fit(model, features)

        return fit

    for model in (KMeans, MiniBatchKMeans):
        monkeypatch.setattr(model, "fit", check_fit(model.fit))

    results = run_baselines(split)

    assert set(results) == {"sequential_kmeanspp", "minibatch_kmeans"}
    for result in results.values():
        assert result["centroids"].shape == (5, FEATURE_DIM)
        assert result["labels"].shape == (len(split),)
        assert result["n_iters"] > 0
        assert result["wall_time"] > 0
        offsets = split.astype(np.float64) - result["centroids"][result["labels"]]
        assert result["inertia"] == pytest.approx(np.sum(offsets**2), rel=1e-5)
    np.testing.assert_array_equal(split, X.astype(DTYPE))


def test_fraud_values_do_not_affect_reproducible_fits():
    X, groups = make_blobs(n_samples=200, n_features=FEATURE_DIM, centers=5, random_state=42)
    X = X.astype(DTYPE)
    no_fraud = np.zeros(len(X), dtype=np.uint8)
    fraud = (groups == 2).astype(np.uint8)

    first = run_baselines(X, no_fraud, seed=13)
    second = run_baselines(X, fraud, seed=13)

    for method, result in first.items():
        np.testing.assert_array_equal(result["labels"], second[method]["labels"])
        np.testing.assert_array_equal(result["centroids"], second[method]["centroids"])
        assert result["inertia"] == second[method]["inertia"]


@pytest.mark.parametrize("shape", [(19,), (20, 1)])
def test_rejects_mismatched_fraud_vector(shape):
    with pytest.raises(ValueError, match="aligned with X"):
        run_baselines(np.zeros((20, FEATURE_DIM), dtype=DTYPE), np.zeros(shape))
