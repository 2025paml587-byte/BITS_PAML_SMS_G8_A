# BITS_PAML_SMS_G8_A
This is Scalable ML Systems Group 8 Assignment Repo

# BITS_PAML_SMS_G8_A — Scalable K-Means Clustering & Anomaly Detection on PaySim - Assignment 2

**Course:** Scalable Machine Learning Systems (BITS WILP)  
**Group:** Group 8  
**Dataset:** [PaySim Mobile Money Transactions](https://kaggle.com) (`n = 6,362,620` rows, `d = 10` features, `k = 5` clusters)  
**Architecture:** Python `multiprocessing` + zero-copy `shared_memory` NumPy arrays + `K-Means||` parallel initialization + Distributed Map–Combine–Reduce Lloyd's algorithm.

---

## Team Ownership & Module Matrix (25% Equal Split)

| Member | Student Name | Roll Number | Primary Module(s) | Responsibility |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1** | BHALLAMUDI VENKATA SRINIVAS KIRAN | `2025paml587` | `src/evaluation.py`, `config.py` | Strong/Data/`k`-Sensitivity scaling runs, BSP overhead profiling, speedup charts, & hypothesis validation |
| **Member 2** | ANISHA PRAKASH DALSANIA | `2025paml574` | `src/data_pipeline.py`, `docs/` | Leakage-free PaySim preprocessing, `float32` `.npy` caching, & final `.docx` report compilation |
| **Member 3** | SOURAV KUMAR | `2025paml606` | `src/parallel_kmeans.py` | Zero-copy `shared_memory` worker pool, `K-Means\|\|` initialization, & Parallel Lloyd's Map–Combine–Reduce |
| **Member 4** | CHETAN RAGHAV | `2025paml605` | `src/baselines.py`, `tests/` | Sequential `K-Means++`, Random-Init, & Mini-Batch benchmarks; Inertia, Silhouette, ARI, & fraud lift analysis |

---

## Repository Structure

```text
BITS_PAML_SMS_G8_A/
├── README.md                  # Setup instructions, team matrix, & run commands
├── requirements.txt           # Pinned Python dependencies
├── .gitignore                 # Blocks large PaySim CSV/NPY files (>100 MB) from Git
├── config.py                  # Shared hyperparameters, file paths, & memory contracts
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py       # Preprocessing & float32 shared-memory cache builder
│   ├── parallel_kmeans.py     # K-Means|| + Distributed Lloyd's engine
│   ├── baselines.py           # Sequential & Mini-Batch baselines + clustering metrics
│   └── evaluation.py          # Scaling benchmarks & matplotlib figure generator
├── notebooks/
│   └── Group8_A2_Starter.ipynb  # End-to-end interactive execution notebook
├── tests/
│   └── test_pipeline_and_sync.py # Fast synthetic unit tests (no CSV required)
├── data/                      # Local-only directory for PaySim CSV & .npy cache (gitignored)
│   └── .gitkeep
├── results/
│   ├── tables/                # Exported benchmark CSV tables
│   └── figures/               # High-DPI plots for Group8_A2_Final_Report.docx
└── docs/                      # Planning trackers, architecture specs, & final submission
```

---

## Quickstart Setup

### 1. Clone & Create Virtual Environment
```bash
git clone https://github.com
cd BITS_PAML_SMS_G8_A

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add PaySim Dataset
1. Download `PS_20174392719_1491204439457_log.csv` from Kaggle or from https://wilpbitspilaniacin0-my.sharepoint.com/:x:/g/personal/2025paml587_wilp_bits-pilani_ac_in/IQDHlUqzikgSTrq0HsWjvaCxAXwl8nTQOq6Y7GVmjg_w2S8?e=6WVVZK.
2. Place it inside `data/` (which is ignored by Git):
   ```text
   data/PS_20174392719_1491204439457_log.csv
   ```

### 3. Run Pipeline & Benchmarks
```bash
# Step 1: Preprocess PaySim into zero-copy float32 .npy cache (Member 2)
python -m src.data_pipeline

# Step 2: Run the sequential and Mini-Batch baselines (Member 4)
python -m src.baselines

# Step 3: Execute Strong Scaling, Data Scaling, & k-Sensitivity sweeps (Member 1 & 3)
python -m src.evaluation
```

For Checkpoint 1 (T-07), pass the prepared 500,000-row stratified PaySim feature matrix and its matching fraud vector. Substitute the paths below for your local files. Both baselines fit the same rows and report fit time, full-split inertia, and iterations.

```bash
python -m src.baselines --x-path data/paysim_500k_X_float32.npy --fraud-path data/paysim_500k_isFraud_uint8.npy
```

To smoke-test the runners without PaySim, run `python -m src.baselines --synthetic-rows 100000`.

After building the full PaySim cache, run `python -m scripts.run_m4_quality` for the four-method
comparison, the 1/2/4/8-worker stability check, and post-hoc fraud evaluation. The default run
uses seeds 42, 100, and 2026 and writes CSVs to `results/tables/` and figures to `results/figures/`.
For a prepared slice, pass both `--x-path` and `--fraud-path` and use `--tables-dir` and
`--figures-dir` to save its outputs separately.

---

## Git Branching Convention
* `main` — Protected integration branch (PR review required before merge)
* `feat/m1-scaling-eval` — Kiran (`evaluation.py`, `results/`)
* `feat/m2-data-pipeline` — Anisha (`data_pipeline.py`, `docs/`)
* `feat/m3-parallel-engine` — Sourav (`parallel_kmeans.py`)
* `feat/m4-baselines-quality` — Chetan (`baselines.py`, `tests/`)
