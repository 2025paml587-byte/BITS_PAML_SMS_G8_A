"""
CLI Runner for Task T-05 (Role A — Data & Pipeline Lead):
Verifies PaySim float32 cache parity, validates balanced worker shard skew
across P in {1, 2, 4, 8}, audits weak-scaling slices (25%, 50%, 100%),
and logs results to results/tables/a3/a3_dataset_shard_audit.csv.

Usage (from repository root):
    python scripts/a3/01_prepare_shards.py
    python scripts/a3/01_prepare_shards.py --synthetic-rows 100000
"""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

# Ensure repository root is importable regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    A3_TABLES_DIR,
    DTYPE,
    EXPECTED_ROWS,
    FEATURE_DIM,
    RANDOM_SEED,
    WORKER_COUNTS,
)
from src.a3.shard_manager import (
    compute_worker_shards,
    get_feature_subset,
    get_weak_scaling_slice,
    load_processed_paysim,
    verify_base_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify PaySim float32 shards and weak-scaling slices for Assignment 3."
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        help="Optional synthetic row count for smoke testing without the PaySim .npy cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=" * 72)
    print("Assignment 3 (T-05) — Dataset Parity & Shard Audit")
    print("=" * 72)

    # 1. Load & Benchmark Cache Access Time
    t0 = time.perf_counter()
    if args.synthetic_rows is not None:
        rng = np.random.default_rng(RANDOM_SEED)
        X = rng.standard_normal((args.synthetic_rows, FEATURE_DIM)).astype(DTYPE)
        y_fraud = (rng.random(args.synthetic_rows) < 0.0013).astype(np.int8)
        expected_rows = args.synthetic_rows
        source_mode = "synthetic_smoke_test"
    else:
        X, y_fraud = load_processed_paysim(mmap_mode="r")
        expected_rows = EXPECTED_ROWS
        source_mode = "paysim_float32_mmap"
    load_time_s = time.perf_counter() - t0

    # 2. Schema & Integrity Parity Check
    audit_summary = verify_base_dataset(
        X=X,
        y_fraud=y_fraud,
        expected_rows=expected_rows,
        expected_dim=FEATURE_DIM,
    )
    print(
        f"[OK] Dataset verified ({source_mode}): "
        f"n={audit_summary['n_rows']:,}, d={audit_summary['n_features']}, "
        f"dtype={audit_summary['dtype']}, RAM={audit_summary['memory_mib']} MiB, "
        f"fraud_rate={audit_summary['fraud_rate_pct']}%, load_time={load_time_s:.4f}s"
    )

    # 3. Audit Strong-Scaling Worker Shards (P in {1, 2, 4, 8})
    audit_records = []
    for p in WORKER_COUNTS:
        shard_ranges, skew_pct = compute_worker_shards(
            total_rows=expected_rows,
            n_workers=p,
            max_allowed_skew_pct=1.0,
        )
        sizes = [end - start for start, end in shard_ranges]
        audit_records.append(
            {
                "experiment_type": "strong_scaling_shard",
                "P_workers": p,
                "slice_pct": 100.0,
                "total_rows": expected_rows,
                "min_worker_rows": min(sizes),
                "max_worker_rows": max(sizes),
                "skew_pct": round(skew_pct, 6),
                "fraud_rate_pct": audit_summary["fraud_rate_pct"],
                "load_time_s": round(load_time_s, 4),
            }
        )
        print(
            f"[OK] Strong Scaling P={p}: rows/worker={min(sizes):,}..{max(sizes):,}, "
            f"skew={skew_pct:.6f}%"
        )

    # 4. Audit Weak-Scaling Slices (P in {1, 2, 4} -> 25%, 50%, 100%)
    for p in [1, 2, 4]:
        t_slice = time.perf_counter()
        X_sub, y_sub = get_weak_scaling_slice(
            X=X,
            y_fraud=y_fraud,
            n_workers=p,
            base_workers=4,
            seed=RANDOM_SEED,
        )
        slice_time_s = time.perf_counter() - t_slice
        shard_ranges, skew_pct = compute_worker_shards(
            total_rows=X_sub.shape[0],
            n_workers=p,
            max_allowed_skew_pct=1.0,
        )
        sizes = [end - start for start, end in shard_ranges]
        sub_fraud_rate = float(np.mean(y_sub) * 100.0) if y_sub is not None else 0.0

        audit_records.append(
            {
                "experiment_type": "weak_scaling_slice",
                "P_workers": p,
                "slice_pct": round((p / 4) * 100.0, 1),
                "total_rows": int(X_sub.shape[0]),
                "min_worker_rows": min(sizes),
                "max_worker_rows": max(sizes),
                "skew_pct": round(skew_pct, 6),
                "fraud_rate_pct": round(sub_fraud_rate, 4),
                "load_time_s": round(slice_time_s, 4),
            }
        )
        print(
            f"[OK] Weak Scaling P={p} ({int((p / 4) * 100)}%): "
            f"n={X_sub.shape[0]:,}, rows/worker={min(sizes):,}, "
            f"fraud_rate={sub_fraud_rate:.4f}%, slice_time={slice_time_s:.4f}s"
        )

    # 5. Verify Feature Subsets for EXP-05 (d=6 vs d=10)
    X_d6 = get_feature_subset(X[:1000], use_numeric_only=True)
    X_d10 = get_feature_subset(X[:1000], use_numeric_only=False)
    assert X_d6.shape == (1000, 6) and X_d10.shape == (1000, 10)
    print(f"[OK] Feature subset check passed: d=6 -> {X_d6.shape}, d=10 -> {X_d10.shape}")

    # 6. Export Audit Table to results/tables/a3/
    out_csv = A3_TABLES_DIR / "a3_dataset_shard_audit.csv"
    df_audit = pd.DataFrame(audit_records)
    df_audit.to_csv(out_csv, index=False)
    print("-" * 72)
    print(f"Saved shard audit table to: {out_csv}")


if __name__ == "__main__":
    main()