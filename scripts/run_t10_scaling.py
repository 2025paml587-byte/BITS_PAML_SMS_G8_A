import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_pipeline import load_paysim_prepared
from src.evaluation import run_data_scaling, run_k_sensitivity

def main():
    print("Loading & preprocessing full 6.36M PaySim dataset...")
    X, y_fraud, meta = load_paysim_prepared(use_cache=True)
    print(f"Loaded X: shape={X.shape}, dtype={X.dtype}, fraud_rate={y_fraud.mean()*100:.3f}%")

    print("\n=== Running T-10 Part A: Data Volume Scaling (P=4, k=5) ===")
    df_data = run_data_scaling(
        X=X,
        fractions=[0.25, 0.5, 0.75, 1.0],
        n_workers=4,
        k=5,
        seeds=[42, 100, 2026],
    )
    print(df_data.to_string(index=False))
    df_data.to_csv("results/tables/data_scaling.csv", index=False)
    print(f"Saved results/tables/data_scaling.csv ({len(df_data)} rows)")

    print("\n=== Running T-10 Part B: Cluster Count (k) Sensitivity (P=4, n=6.36M) ===")
    df_k = run_k_sensitivity(
        X=X,
        k_grid=[2, 5, 8],
        n_workers=4,
        seeds=[42, 100, 2026],
    )
    print(df_k.to_string(index=False))
    df_k.to_csv("results/tables/k_sweep.csv", index=False)
    print(f"Saved results/tables/k_sweep.csv ({len(df_k)} rows)")

    print("\nSUCCESS: T-10 sweeps completed! Check results/tables/ for updated CSV logs.")

if __name__ == "__main__":
    main()
