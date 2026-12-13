"""
src/data_pipeline.py — Leakage-Free PaySim Preprocessing & Shared-Memory Cache Builder
Owner: Member 2 — ANISHA PRAKASH DALSANIA (2025paml574)

Implements Tasks T-02, T-08, T-12 from Group8_A2_Project_Tracker-v6.xlsx:
  * T-02: Leakage-free loader (drop IDs/fraud flags -> log1p -> one-hot `type` -> StandardScaler).
  * T-08: Full 6.36M float32 .npy cache + checksummed stratified shards (100k..6.36M).
  * T-12: Post-hoc cluster -> fraud risk-tier profiling (consumed once Member 3's labels exist).

Public interface (consumed by Members 1, 3, 4 per the Role Matrix Interface Contract):
    load_paysim_prepared() -> (X: float32 (n, 10), y_fraud: int8 (n,), meta: dict)
"""
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    ALL_FEATURE_NAMES,
    CATEGORICAL_COL,
    DATA_DIR,
    DROP_COLS,
    DTYPE,
    EXPECTED_ROWS,
    FEATURE_DIM,
    FIGURES_DIR,
    LABEL_COL,
    LOG1P_COLS,
    PROCESSED_FRAUD_NPY,
    PROCESSED_X_NPY,
    RANDOM_SEED,
    RAW_PAYSIM_CSV,
    SCALER_STATS_NPZ,
    TABLES_DIR,
    TRANSACTION_CATEGORIES,
)

SHARDS_DIR = DATA_DIR / "shards"

# T-08: stratified subset sizes required for Member 1/3's data-volume scaling runs
STRATIFIED_FRACTIONS: Dict[str, int] = {
    "100k": 100_000,
    "500k": 500_000,
    "1M": 1_000_000,
    "3M": 3_000_000,
    "6.36M": EXPECTED_ROWS,
}


@dataclass
class PreparedDataset:
    """Return payload of the leakage-free preprocessing pipeline."""
    X: np.ndarray
    y_fraud: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    feature_names: List[str]
    source: str


# ==============================================================================
# Synthetic fallback (so Members 1, 3, 4 can unit-test before the full cache exists)
# ==============================================================================
def generate_synthetic_paysim(n_rows: int = 200_000, seed: int = RANDOM_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Generates a realistic 10-feature PaySim-shaped float32 matrix + synthetic fraud labels."""
    rng = np.random.default_rng(seed)
    step = rng.integers(1, 744, size=n_rows).astype(np.float64)
    tx_types = rng.choice(
        TRANSACTION_CATEGORIES, size=n_rows, p=[0.22, 0.35, 0.01, 0.34, 0.08],
    )
    amount = np.exp(rng.normal(10.8, 1.6, size=n_rows))
    old_org = np.exp(rng.normal(10.5, 2.2, size=n_rows)) * (rng.random(n_rows) > 0.33)
    new_org = np.maximum(0.0, old_org - amount * np.isin(tx_types, ["CASH_OUT", "TRANSFER", "PAYMENT", "DEBIT"]))
    old_dst = np.exp(rng.normal(11.0, 2.0, size=n_rows)) * (tx_types != "PAYMENT")
    new_dst = old_dst + amount * np.isin(tx_types, ["CASH_OUT", "TRANSFER"])

    df = pd.DataFrame({
        "step": step, "amount": amount,
        "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
        "oldbalanceDest": old_dst, "newbalanceDest": new_dst,
        "type_CASH_OUT": (tx_types == "CASH_OUT").astype(np.float64),
        "type_DEBIT": (tx_types == "DEBIT").astype(np.float64),
        "type_PAYMENT": (tx_types == "PAYMENT").astype(np.float64),
        "type_TRANSFER": (tx_types == "TRANSFER").astype(np.float64),
    })
    for col in LOG1P_COLS:
        df[col] = np.log1p(np.maximum(0.0, df[col]))

    scaler = StandardScaler()
    X = np.ascontiguousarray(scaler.fit_transform(df[ALL_FEATURE_NAMES]), dtype=DTYPE)
    y_fraud = ((np.isin(tx_types, ["TRANSFER", "CASH_OUT"])) & (amount > np.percentile(amount, 98.5))).astype(np.int8)
    return X, y_fraud


# ==============================================================================
# T-02: Leakage-free feature engineering + scaling
# ==============================================================================
def _engineer_features(raw: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """Drops IDs/fraud flags, log1p's monetary columns, and one-hot encodes `type`."""
    y_fraud = (
        raw[LABEL_COL].to_numpy(dtype=np.int8) if LABEL_COL in raw.columns
        else np.zeros(len(raw), dtype=np.int8)
    )
    df = raw.drop(columns=[c for c in DROP_COLS if c in raw.columns], errors="ignore")
    for col in LOG1P_COLS:
        df[col] = np.log1p(np.maximum(0.0, df[col].to_numpy(dtype=np.float64)))

    dummies = pd.get_dummies(df[CATEGORICAL_COL], prefix=CATEGORICAL_COL, drop_first=True, dtype=np.float64)
    df = pd.concat([df.drop(columns=[CATEGORICAL_COL]), dummies], axis=1)
    for col in ALL_FEATURE_NAMES:
        if col not in df.columns:
            df[col] = 0.0
    return df[ALL_FEATURE_NAMES], y_fraud


def _fit_scale(df: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    X = np.ascontiguousarray(scaler.fit_transform(df.to_numpy(dtype=np.float64)), dtype=DTYPE)
    assert not np.isnan(X).any(), "Leakage-free pipeline invariant violated: NaNs found in scaled matrix."
    return X, scaler


def _persist_cache(X: np.ndarray, y: np.ndarray, scaler: StandardScaler) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(PROCESSED_X_NPY, X)
    np.save(PROCESSED_FRAUD_NPY, y)
    np.savez(
        SCALER_STATS_NPZ,
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        feature_names=np.array(ALL_FEATURE_NAMES),
    )


def _load_scaler_stats() -> Tuple[np.ndarray, np.ndarray]:
    if SCALER_STATS_NPZ.exists():
        npz = np.load(SCALER_STATS_NPZ, allow_pickle=True)
        return npz["mean"].astype(np.float32), npz["scale"].astype(np.float32)
    return np.zeros(FEATURE_DIM, dtype=np.float32), np.ones(FEATURE_DIM, dtype=np.float32)


def load_and_preprocess_paysim(
    csv_path: Path = RAW_PAYSIM_CSV,
    use_cache: bool = True,
    persist_cache: bool = True,
) -> PreparedDataset:
    """Loads the cached float32 matrix, or builds it from the raw CSV, or falls back to synthetic data."""
    if use_cache and PROCESSED_X_NPY.exists() and PROCESSED_FRAUD_NPY.exists():
        t0 = time.perf_counter()
        X = np.ascontiguousarray(np.load(PROCESSED_X_NPY, mmap_mode="r"), dtype=DTYPE)
        y = np.load(PROCESSED_FRAUD_NPY)
        mean, scale = _load_scaler_stats()
        print(f"[data_pipeline] Cache hit: X={X.shape} ({X.nbytes / 1e6:.2f} MB) in {time.perf_counter() - t0:.2f}s")
        return PreparedDataset(X, y, mean, scale, ALL_FEATURE_NAMES, "cached_paysim")

    csv_path = Path(csv_path)
    if csv_path.exists():
        t0 = time.perf_counter()
        raw = pd.read_csv(csv_path)
        df, y = _engineer_features(raw)
        X, scaler = _fit_scale(df)
        assert X.shape[1] == FEATURE_DIM, f"Expected {FEATURE_DIM} features, got {X.shape[1]}"
        if persist_cache:
            _persist_cache(X, y, scaler)
        print(f"[data_pipeline] Preprocessed full PaySim CSV: X={X.shape} ({X.nbytes / 1e6:.2f} MB) "
              f"in {time.perf_counter() - t0:.2f}s, fraud_rate={y.mean() * 100:.4f}%")
        return PreparedDataset(X, y, scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32),
                                ALL_FEATURE_NAMES, "full_paysim")

    print(f"[data_pipeline] '{csv_path}' not found. Generating synthetic PaySim benchmark (200k x {FEATURE_DIM}).")
    X, y = generate_synthetic_paysim()
    return PreparedDataset(X, y, np.zeros(FEATURE_DIM, np.float32), np.ones(FEATURE_DIM, np.float32),
                            ALL_FEATURE_NAMES, "synthetic_fallback")


def load_paysim_prepared(
    csv_path: Path = RAW_PAYSIM_CSV,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Primary interface consumed by Members 1, 3, 4: returns (X, y_fraud, scaler metadata)."""
    ds = load_and_preprocess_paysim(csv_path, use_cache)
    meta = {
        "mean": ds.scaler_mean,
        "scale": ds.scaler_scale,
        "feature_names": ds.feature_names,
        "source": ds.source,
    }
    return ds.X, ds.y_fraud, meta


# ==============================================================================
# T-08: Checksummed stratified shards + quick stratified samples (50k/10k splits)
# ==============================================================================
def _stratified_subset_indices(y: np.ndarray, n_sub: int, seed: int = RANDOM_SEED) -> np.ndarray:
    n_total = y.shape[0]
    if n_sub >= n_total:
        return np.arange(n_total)
    sub_idx, _ = train_test_split(
        np.arange(n_total), train_size=n_sub, stratify=y, random_state=seed
    )
    return np.sort(sub_idx)


def get_stratified_sample(
    X: np.ndarray, y: np.ndarray, n: int, seed: int = RANDOM_SEED
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns a fraud-rate-stratified random sample of `n` rows (e.g., 50k/10k quick-test splits)."""
    idx = _stratified_subset_indices(y, n, seed)
    return np.ascontiguousarray(X[idx], dtype=DTYPE), y[idx]


def build_stratified_shards(
    X: np.ndarray,
    y: np.ndarray,
    fractions: Dict[str, int] = STRATIFIED_FRACTIONS,
    out_dir: Path = SHARDS_DIR,
) -> Dict[str, dict]:
    """T-08: builds checksummed stratified subsets (100k..6.36M) for teammates' scaling benchmarks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, dict] = {}
    for label, n_sub in fractions.items():
        X_sub, y_sub = get_stratified_sample(X, y, n_sub)
        x_path = out_dir / f"paysim_X_{label}.npy"
        y_path = out_dir / f"paysim_y_{label}.npy"
        np.save(x_path, X_sub)
        np.save(y_path, y_sub)
        manifest[label] = {
            "rows": int(X_sub.shape[0]),
            "fraud_rate_pct": round(float(y_sub.mean()) * 100, 4),
            "x_sha256": hashlib.sha256(X_sub.tobytes()).hexdigest(),
            "y_sha256": hashlib.sha256(y_sub.tobytes()).hexdigest(),
        }
    with open(out_dir / "checksums.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


# ==============================================================================
# T-12: Post-hoc cluster -> fraud risk-tier profiling
# ==============================================================================
def profile_cluster_fraud_risk(
    labels: np.ndarray,
    y_fraud: np.ndarray,
    k: Optional[int] = None,
    out_path: Path = TABLES_DIR / "cluster_profiles.csv",
) -> pd.DataFrame:
    """Maps cluster assignments back to held-out isFraud labels for risk-tier profiling (no label leakage
    into clustering itself — isFraud is only ever used here, post-hoc, after labels are produced)."""
    k = k if k is not None else int(labels.max()) + 1
    global_rate = float(y_fraud.mean())
    rows = []
    for c in range(k):
        mask = labels == c
        n_c = int(mask.sum())
        fraud_c = int(y_fraud[mask].sum())
        rate_c = fraud_c / n_c if n_c else 0.0
        lift = rate_c / global_rate if global_rate > 0 else 0.0
        rows.append({
            "cluster": c,
            "n_rows": n_c,
            "fraud_count": fraud_c,
            "fraud_rate_pct": round(rate_c * 100, 4),
            "fraud_lift_vs_global": round(lift, 3),
        })
    df = pd.DataFrame(rows).sort_values("fraud_lift_vs_global", ascending=False).reset_index(drop=True)

    lifts = df["fraud_lift_vs_global"]
    lo, hi = lifts.quantile(0.33), lifts.quantile(0.67)
    df["risk_tier"] = pd.cut(lifts, bins=[-np.inf, lo, hi, np.inf], labels=["Low", "Medium", "High"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


# ==============================================================================
# Sanity-check plots for Report Section 1 (raw vs. log1p+StandardScaler distributions)
# ==============================================================================
def generate_pipeline_sanity_plots(
    raw_sample: pd.DataFrame, X_sample: np.ndarray, out_dir: Path = FIGURES_DIR
) -> None:
    """Plots raw (right-skewed) vs. transformed `amount` distribution as leakage-free pipeline evidence."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    axes[0].hist(raw_sample["amount"], bins=60, color="#C0392B", alpha=0.85)
    axes[0].set_title("Raw `amount` (Right-Skewed)", fontweight="bold")
    axes[0].set_xlabel("Transaction Amount")
    axes[0].set_ylabel("Frequency")
    axes[0].grid(True, alpha=0.3)

    amount_idx = ALL_FEATURE_NAMES.index("amount")
    axes[1].hist(X_sample[:, amount_idx], bins=60, color="#1B5E20", alpha=0.85)
    axes[1].set_title("log1p + StandardScaler `amount`", fontweight="bold")
    axes[1].set_xlabel("Scaled Feature Value")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "pipeline_sanity_checks.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.perf_counter()
    X_data, y_fraud_data, meta_data = load_paysim_prepared()
    print(
        f"[data_pipeline] source={meta_data['source']} shape={X_data.shape} dtype={X_data.dtype} "
        f"fraud_rate={y_fraud_data.mean() * 100:.4f}% total_time={time.perf_counter() - t0:.2f}s"
    )

    if RAW_PAYSIM_CSV.exists():
        raw_sample_df = pd.read_csv(RAW_PAYSIM_CSV, nrows=50_000)
        generate_pipeline_sanity_plots(raw_sample_df, X_data[:50_000])
        manifest_data = build_stratified_shards(X_data, y_fraud_data)
        print(f"[data_pipeline] Wrote {len(manifest_data)} checksummed shards to {SHARDS_DIR}")
        print(f"[data_pipeline] Wrote sanity-check plot to {FIGURES_DIR / 'pipeline_sanity_checks.png'}")
    else:
        print("[data_pipeline] Skipping shard/plot generation (raw CSV not found); ran in fallback mode only.")
