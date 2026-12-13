import os
import sys
import numpy as np
from sklearn.metrics import adjusted_rand_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_pipeline import generate_synthetic_paysim
from src.parallel_kmeans import ParallelKMeans


def main():
    X, y = generate_synthetic_paysim(n_rows=500_000, seed=42)
    print(f"Dry run data: shape={X.shape}, dtype={X.dtype}, fraud_rate={y.mean()*100:.3f}%")

    results = {}
    for p in [1, 2, 4]:
        model = ParallelKMeans(
            n_clusters=5,
            n_workers=p,
            init_method="kmeans||",
            max_iter=30,
            random_state=42,
        )
        res = model.fit(X)
        labels = model.predict(X, res.centroids)
        results[p] = (res, labels)
        print(
            f"P={p} | Total: {res.total_time_s:.3f}s | Init: {res.init_time_s:.3f}s | "
            f"Lloyd: {res.lloyd_time_s:.3f}s | Iters: {res.n_iter} | Inertia: {res.inertia:.2f}"
        )

    ari_1_2 = adjusted_rand_score(results[1][1], results[2][1])
    ari_1_4 = adjusted_rand_score(results[1][1], results[4][1])
    print(f"Parity Check -> ARI(P=1 vs P=2): {ari_1_2:.4f} | ARI(P=1 vs P=4): {ari_1_4:.4f}")

    assert ari_1_2 > 0.99 and ari_1_4 > 0.99, "Parity check failed across worker counts!"
    print("SUCCESS: Checkpoint 1 500k dry run passed!")


if __name__ == "__main__":
    main()
