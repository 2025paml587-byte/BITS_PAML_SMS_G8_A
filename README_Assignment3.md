# BITS_PAML_SMS_G8_A
This is Scalable ML Systems Group 8 Assignment Repo

# BITS_PAML_SMS_G8_A — Scalable K-Means Clustering & Anomaly Detection on PaySim

**Course:** Scalable Machine Learning Systems (BITS WILP — PCAM ZG518 / PS_4)  
**Group:** Group 8  
**Continuity Lifecycle:** Assignment 1 (Cost Model) -> Assignment 2 (BSP Implementation) -> Assignment 3 (Empirical Benchmarking & ADR)  
**Dataset:** [PaySim Mobile Money Transactions](https://www.kaggle.com/datasets/ealaxi/paysim1) (`n = 6,362,620` rows, `d = 10` features, `k = 5` clusters, `float32` = `242.71 MiB`)  
**Architecture:** Python `multiprocessing` + zero-copy POSIX `shared_memory` NumPy arrays + `K-Means||` parallel initialization (`r = 5, l = 10`) + Map–Combine–Reduce–Broadcast Lloyd's algorithm.

---

## Assignment 3 Team Ownership & Module Matrix (25% Equal Split)

| Role & Member | Student Name | Roll Number | Owned A3 Paths | Assignment 3 Responsibilities |
| :--- | :--- | :--- | :--- | :--- |
| **Role A (Data & Report Lead)** | BHALLAMUDI VENKATA SRINIVAS KIRAN | `2025paml587` | `config.py`, `src/a3/shard_manager.py`, `scripts/a3/01_prepare_shards.py`, `docs/Assignment3/Group8_A3.docx`, `README.md` | PaySim schema parity (`n = 6.36M, d = 10, float32`), balanced shard & weak-scaling slices (25%–100%), fraud enrichment stability, and final report compilation |
| **Role B (Systems & Telemetry)** | ANISHA PRAKASH DALSANIA | `2025paml574` | `src/a3/telemetry.py`, `src/a3/scaling_runner.py`, `scripts/a3/02_run_scaling.py`, `results/tables/a3/` | Per-iteration stage telemetry (init, worker GEMM compute, BSP barrier wait, IPC bytes, peak RSS MB) and Strong/Weak Scaling sweeps (`P in {1,2,4,8}`) |
| **Role C (Algorithms & Ablations)** | SOURAV KUMAR | `2025paml606` | `src/a3/ablations.py`, `scripts/a3/03_run_ablations.py`, `tests/a3/test_a3_parity.py` | Algorithmic parity (`P=1` vs. `P=4`), `K-Means||` vs. `k-means++` vs. random init ablations, Combiner ON/OFF payload compression, and Mini-Batch trade-offs |
| **Role D (Cost & Recommendations)** | CHETAN RAGHAV | `2025paml605` | `src/a3/cost_model_validator.py`, `scripts/a3/04_validate_and_plot.py`, `notebooks/Group8_A3.ipynb`, `results/figures/a3/` | `(k, d)` crossover sweeps, A1 `O(n*k*d/P)` & alpha-beta cost-model audit, Hypothesis H1–H3 verdicts, 300-DPI figures, and `Group8_A3.ipynb` |

---

## Repository Structure

```text
BITS_PAML_SMS_G8_A/
├── README.md                          # Setup instructions, A3 team matrix, & run commands
├── requirements.txt                   # Pinned Python dependencies
├── .gitignore                         # Excludes PaySim CSV/NPY binaries (>100 MB) from Git
├── config.py                          # Locked schema constants, A2 paths & A3_TABLES_DIR / A3_FIGURES_DIR
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py               # Shared deterministic PaySim preprocessing & float32 cache builder
│   ├── parallel_kmeans.py             # Frozen A2 shared-memory BSP Map-Combine-Reduce & K-Means|| engine
│   ├── baselines.py                   # Frozen A2 sequential & Mini-Batch baselines + clustering metrics
│   ├── evaluation.py                  # Frozen A2 scaling benchmarks & figure generator
│   └── a3/                            # Isolated Assignment 3 benchmarking & validation modules
│       ├── __init__.py
│       ├── shard_manager.py           # Deterministic 25%/50%/75%/100% weak-scaling slices & skew checks
│       ├── telemetry.py               # Per-iteration compute, BSP barrier wait, IPC bytes & peak RSS tracker
│       ├── scaling_runner.py          # Multi-seed Strong Scaling (P), Weak Scaling (n/P) & (k, d) sweeps
│       ├── ablations.py               # K-Means|| vs random init, Combiner ON/OFF & Mini-Batch benchmarks
│       └── cost_model_validator.py    # Audits empirical logs vs. A1 O(n*k*d/P) & alpha-beta predictions
├── scripts/
│   ├── checkpoint1_dryrun.py          # Frozen A2 scripts
│   ├── run_m4_quality.py
│   ├── run_t10_scaling.py
│   ├── verification_script.py
│   └── a3/                            # Reproducible Assignment 3 CLI runners (run from repo root)
│       ├── 01_prepare_shards.py       # Verifies PaySim float32 cache & materializes weak-scaling slices
│       ├── 02_run_scaling.py          # Runs Strong Scaling, Weak Scaling & (k, d) sweeps across 3 seeds
│       ├── 03_run_ablations.py        # Runs Initialization, Combiner ON/OFF & Mini-Batch ablations
│       └── 04_validate_and_plot.py    # Runs A1 cost-model audit & exports 300-DPI PNGs to results/figures/a3/
├── tests/
│   ├── test_baselines.py              # Frozen A2 unit tests (17 passing tests)
│   ├── test_data_pipeline.py
│   ├── test_parallel_kmeans.py
│   ├── test_quality.py
│   └── a3/
│       └── test_a3_parity.py          # Assignment 3 parity, combiner byte-count & telemetry schema tests
├── notebooks/
│   ├── Group8_A2.ipynb                # Frozen Assignment 2 submission notebook
│   └── Group8_A3.ipynb                # End-to-end Assignment 3 experimentation & analysis notebook
├── data/                              # Local-only directory for PaySim CSV & .npy cache (gitignored)
│   └── .gitkeep
├── results/
│   ├── tables/
│   │   ├── a2/                        # Frozen Assignment 2 CSV tables (12 files)
│   │   └── a3/                        # Assignment 3 multi-seed CSV logs (exp01..exp05 & cost audit)
│   └── figures/
│       ├── a2/                        # Frozen Assignment 2 PNG charts
│       └── a3/                        # Assignment 3 300-DPI PNG figures
└── docs/
    ├── Assignment1/                   # Archived Assignment 1 report (Group8_A1.docx)
    ├── Assignment2/                   # Archived Assignment 2 report, role matrix & section drafts
    └── Assignment3/                   # A3 Role Matrix, Repo Spec, Tracker, Viva Prep Sheet & Group8_A3.docx
```

---

## Quickstart Setup

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com/2025paml587-byte/BITS_PAML_SMS_G8_A.git
cd BITS_PAML_SMS_G8_A

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add PaySim Dataset
1. Download `PS_20174392719_1491204439457_log.csv` from Kaggle or from the [Group 8 SharePoint Archive](https://wilpbitspilaniacin0-my.sharepoint.com/:x:/g/personal/2025paml587_wilp_bits-pilani_ac_in/IQDHlUqzikgSTrq0HsWjvaCxAXwl8nTQOq6Y7GVmjg_w2S8?e=6WVVZK).
2. Place it inside `data/` (ignored by Git):
   ```text
   data/PS_20174392719_1491204439457_log.csv
   ```
3. Build the cached `float32` memory-mapped arrays (`242.71 MiB`):
   ```bash
   python -m src.data_pipeline
   ```

### 3. Run Verification Tests & Assignment 3 Benchmarks
```bash
# Verify all Assignment 2 & Assignment 3 unit tests pass
pytest

# Assignment 3 Pipeline (run from repository root):
python scripts/a3/01_prepare_shards.py
python scripts/a3/02_run_scaling.py
python scripts/a3/03_run_ablations.py
python scripts/a3/04_validate_and_plot.py
```

---

## Team Git Workflow & Isolation Rules (Assignment 3)

1. **Always Branch from `main`:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/<member#>-a3-<role-or-topic>
   ```
2. **Keep Assignment 2 Frozen:** Never modify or delete files inside `docs/Assignment1/`, `docs/Assignment2/`, `results/tables/a2/`, `results/figures/a2/`, `notebooks/Group8_A2.ipynb`, `src/parallel_kmeans.py`, `src/baselines.py`, or `tests/test_*.py`.
3. **Use `config.py` Constants:** All Assignment 3 modules and notebooks must import `PROCESSED_X_NPY`, `A3_TABLES_DIR` (`results/tables/a3/`), and `A3_FIGURES_DIR` (`results/figures/a3/`) from `config.py`—never hardcode output paths.
4. **Never Commit Raw Data:** Keep PaySim `.csv`, `.npy`, and `.npz` files strictly inside `data/`.
