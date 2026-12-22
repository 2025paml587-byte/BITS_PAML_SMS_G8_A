"""
CLI Runner for Assignment 3 Tasks T-07 (EXP-02 Strong Scaling) & T-08 (EXP-03 Weak Scaling).
Exports:
  - results/tables/a3/a3_exp02_strong_scaling.csv
  - results/tables/a3/a3_exp03_weak_scaling.csv

Usage:
    python scripts/a3/02_run_scaling.py --synthetic-rows 80000
    python scripts/a3/02_run_scaling.py
"""

import argparse
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import A3_TABLES_DIR, DTYPE, EXPECTED_ROWS, FEATURE_DIM, RANDOM_SEED
from src.a3.scaling_runner import run_strong_scaling_exp02, run_weak_scaling_exp03
from src.a3.shard_manager import load_processed_paysim, verify_base_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A3 Strong & Weak Scaling Benchmarks.")
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=None,
        help="Optional synthetic row count for fast smoke testing.",
    )
    parser.add_argument(
        "--exp",
        choices=["all", "strong", "weak"],
        default="all",
        help="Run strong scaling (EXP-02), weak scaling (EXP-03), or both.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    A3_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if args.synthetic_rows is not None:
        rng = np.random.default_rng(RANDOM_SEED)
        X = rng.standard_normal((args.synthetic_rows, FEATURE_DIM)).astype(DTYPE)
        y_dummy = np.zeros(args.synthetic_rows, dtype=np.int8)
        verify_base_dataset(X=X, y_fraud=y_dummy, expected_rows=args.synthetic_rows)
    else:
        X_mmap, y_mmap = load_processed_paysim(mmap_mode="r")
        verify_base_dataset(X=X_mmap, y_fraud=y_mmap, expected_rows=EXPECTED_ROWS)
        X = np.ascontiguousarray(X_mmap)

    if args.exp in ("all", "strong"):
        df_strong = run_strong_scaling_exp02(X=X)
        out_strong = A3_TABLES_DIR / "a3_exp02_strong_scaling.csv"
        df_strong.to_csv(out_strong, index=False)
        print(f"[SAVED] EXP-02 Strong Scaling -> {out_strong}")

    if args.exp in ("all", "weak"):
        df_weak = run_weak_scaling_exp03(X_full=X)
        out_weak = A3_TABLES_DIR / "a3_exp03_weak_scaling.csv"
        df_weak.to_csv(out_weak, index=False)
        print(f"[SAVED] EXP-03 Weak Scaling   -> {out_weak}")


if __name__ == "__main__":
    main()
