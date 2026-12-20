"""
Shared Configuration & Interface Contract for Group 8 (BITS_PAML_SMS_G8_A).
All modules in src/ import constants from this file to prevent parameter drift.
"""

from pathlib import Path
import numpy as np

# ==============================================================================
# 1. Directory & File Paths
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"

# Assignment 2 output directories (kept unchanged so A2 scripts/notebooks run as-is)
TABLES_DIR = RESULTS_DIR / "tables" / "a2"
FIGURES_DIR = RESULTS_DIR / "figures" / "a2"

# Assignment 3 output directories (separate workspace for A3)
A3_TABLES_DIR = RESULTS_DIR / "tables" / "a3"
A3_FIGURES_DIR = RESULTS_DIR / "figures" / "a3"

# Ensure output directories exist on import
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
A3_TABLES_DIR.mkdir(parents=True, exist_ok=True)
A3_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RAW_PAYSIM_CSV = DATA_DIR / "PS_20174392719_1491204439457_log.csv"
PROCESSED_X_NPY = DATA_DIR / "paysim_X_float32.npy"
PROCESSED_FRAUD_NPY = DATA_DIR / "paysim_isFraud_uint8.npy"
SCALER_STATS_NPZ = DATA_DIR / "paysim_scaler_stats.npz"

# ==============================================================================
# 2. Dataset & Feature Engineering Schema (PaySim: n = 6,362,620, d = 10)
# ==============================================================================
EXPECTED_ROWS = 6_362_620
FEATURE_DIM = 10
DTYPE = np.float32  # 4 bytes/scalar -> ~242.7 MB total matrix in shared_memory

# Columns dropped BEFORE clustering (labels kept strictly for post-hoc evaluation)
DROP_COLS = ["nameOrig", "nameDest", "isFraud", "isFlaggedFraud"]
LABEL_COL = "isFraud"

# Right-skewed monetary columns receiving np.log1p transform
LOG1P_COLS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

# Continuous numeric columns (6) + drop-first one-hot transaction types (4) = 10
NUMERIC_COLS = ["step"] + LOG1P_COLS
CATEGORICAL_COL = "type"
TRANSACTION_CATEGORIES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
OHE_FEATURE_NAMES = [
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]  # CASH_IN is the dropped baseline category
ALL_FEATURE_NAMES = NUMERIC_COLS + OHE_FEATURE_NAMES

# ==============================================================================
# 3. Clustering & Parallel Engine Hyperparameters
# ==============================================================================
RANDOM_SEED = 42
DEFAULT_K = 5                  # Optimal k selected in Assignment 1 (Silhouette = 0.4527)
KMEANS_PARALLEL_ROUNDS = 5     # r = 5 oversampling rounds for K-Means||
OVERSAMPLING_FACTOR = 2 * DEFAULT_K  # l = 2k = 10 expected candidates per round
MAX_LLOYD_ITERS = 50
CONVERGENCE_TOL = 1e-4         # Stop when max centroid shift or rel delta inertia < 1e-4
CHUNK_ROWS = 100_000           # Vectorized distance chunk size per worker to bound L3 cache

# ==============================================================================
# 4. Experimental Evaluation Matrix (Assignment 2 Tracks)
# ==============================================================================
WORKER_COUNTS = [1, 2, 4, 8]               # Track 1: Strong Scaling (P)
DATA_FRACTIONS = [0.25, 0.50, 0.75, 1.00]  # Track 2: Data Scaling (n)
K_SENSITIVITY_VALUES = [2, 5, 8]           # Track 4: Hypothesis 3 (Compute vs BSP Sync)

MINIBATCH_SIZE = 20_000                    # Global batch size (5,000 rows/worker at P=4)
SILHOUETTE_SAMPLE_SIZE = 10_000            # Stratified subsample for O(n^2) silhouette eval