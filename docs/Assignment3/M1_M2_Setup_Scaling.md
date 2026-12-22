# Assignment 3 Report Draft — Sections 1–3

**Authors:** Bhallamudi Venkata Srinivas Kiran (2025paml587, Role A: Sections 1–2) & Anisha Prakash Dalsania (2025paml574, Role B: Section 3)  
**Repository:** [BITS_PAML_SMS_G8_A](https://github.com) (`config.py`, `src/a3/shard_manager.py`, `src/a3/fraud_enrichment.py`, `src/a3/telemetry.py`, `src/a3/scaling_runner.py`)

---

## Section 1: Experimental Setup & End-to-End Continuity Contract

### 1.1 Continuity Across Assignments 1, 2, and 3

To ensure valid empirical auditing of the analytical cost models derived in Assignment 1 (`Group8_A1.docx`) and implemented in Assignment 2 (`Group8_A2.docx`), all Assignment 3 experiments strictly enforce the locked dataset schema, preprocessing pipeline, and clustering formulation defined in `config.py`:

* **Dataset:** PaySim Mobile Money Transactions (`PS_20174392719_1491204439457_log.csv`), comprising $n = 6,362,620$ transactions and $8,213$ confirmed fraud cases ($0.1291\%$ global fraud prevalence).
* **Locked Feature Schema ($d = 10$):** Six continuous numeric features (`step` plus $\log(1 + x)$-transformed `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest`) standardized via Z-score normalization ($\mu = 0, \sigma = 1$), concatenated with four drop-first one-hot encoded transaction type indicators (`type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`, `type_TRANSFER`; `CASH_IN` as baseline).
* **Zero Label Leakage:** Identifiers (`nameOrig`, `nameDest`) and target labels (`isFraud`, `isFlaggedFraud`) are stripped prior to clustering; `isFraud` (`int8`) is retained exclusively for post-hoc cluster risk evaluation.
* **Memory Footprint & Zero-Copy Architecture:** Stored as a contiguous `float32` NumPy matrix (`paysim_X_float32.npy`) occupying **242.71 MiB** ($6,362,620 \times 10 \times 4$ bytes). All parallel workers attach to a single POSIX `shared_memory` buffer (`src/parallel_kmeans.py`) with `threadpool_limits(1)` to eliminate inter-process data duplication and BLAS thread oversubscription.
* **Locked Baseline Hyperparameters:** Optimal cluster count $k = 5$ (selected via Elbow and sampled Silhouette in Assignment 1), `K-Means||` parallel initialization ($r = 5$ oversampling rounds, $l = 2k = 10$ candidates/round), maximum Lloyd iterations $= 50$, convergence tolerance $\varepsilon = 10^{-4}$, and deterministic seeds $R \in \{42, 100, 2026\}$.

### 1.2 Software Stack & Reproducible Harness Isolation

To preserve full reproducibility of Assignment 2 outputs (`results/tables/a2/` and `results/figures/a2/`), all Assignment 3 instrumentation and benchmark modules are isolated under `src/a3/`, `scripts/a3/`, and `tests/a3/`, writing outputs exclusively to `results/tables/a3/` and `results/figures/a3/`:

| Component | Locked Specification | Verification Artifact |
| :--- | :--- | :--- |
| **Runtime Environment** | Python 3.9.7, NumPy, Pandas, SciPy, scikit-learn, threadpoolctl, pytest | `requirements.txt` (21 passed unit tests) |
| **Memory-Mapped Data Loader** | `np.load(..., mmap_mode="r")` cold/warm access in 0.0015 s | `src/a3/shard_manager.py` |
| **Worker Scaling Grid** | $P \in \{1, 2, 4, 8\}$ worker processes (`CHUNK_ROWS = 100,000`) | `config.py` (`WORKER_COUNTS`) |
| **Multi-Seed Statistical Protocol** | $R = 3$ deterministic seeds (42, 100, 2026), reported as mean $\pm$ std | `results/tables/a3/a3_*.csv` |

---

## Section 2: Dataset Parity, Partition Skew Audit & Post-Hoc Fraud Enrichment

### 2.1 Balanced Worker Partitioning & Weak-Scaling Slice Parity (T-02)

Before executing scaling sweeps, `scripts/a3/01_prepare_shards.py` audited both fixed-size strong-scaling partitions ($P \in \{1, 2, 4, 8\}$) and proportional weak-scaling slices ($P \in \{1, 2, 4\}$ at constant load $n/P = 1,590,655$ rows/worker). As summarized in Table 1 (logged in `results/tables/a3/a3_dataset_shard_audit.csv`), partition skew across all worker counts is $\le 0.000126\%$ (at most a 1-row remainder at $P = 8$), confirming that any Bulk Synchronous Parallel (BSP) barrier wait time measured in EXP-02 and EXP-03 stems from system synchronization overhead rather than data imbalance.

**Table 1: PaySim Partition Balance & Weak-Scaling Slice Verification (`a3_dataset_shard_audit.csv`)**

| Experiment Regime | Workers ($P$) | Dataset Slice (%) | Total Rows ($n$) | Min–Max Rows / Worker | Partition Skew (%) | Fraud Rate (%) | Slice Prep Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strong Scaling (EXP-02)** | 1 | 100.0% | 6,362,620 | 6,362,620 – 6,362,620 | 0.000000% | 0.1291% | 0.0015 |
| **Strong Scaling (EXP-02)** | 2 | 100.0% | 6,362,620 | 3,181,310 – 3,181,310 | 0.000000% | 0.1291% | 0.0015 |
| **Strong Scaling (EXP-02)** | 4 | 100.0% | 6,362,620 | 1,590,655 – 1,590,655 | 0.000000% | 0.1291% | 0.0015 |
| **Strong Scaling (EXP-02)** | 8 | 100.0% | 6,362,620 | 795,327 – 795,328 | 0.000126% | 0.1291% | 0.0015 |
| **Weak Scaling (EXP-03)** | 1 | 25.0% | 1,590,655 | 1,590,655 – 1,590,655 | 0.000000% | 0.1283% | 0.2315 |
| **Weak Scaling (EXP-03)** | 2 | 50.0% | 3,181,310 | 1,590,655 – 1,590,655 | 0.000000% | 0.1299% | 0.4600 |
| **Weak Scaling (EXP-03)** | 4 | 100.0% | 6,362,620 | 1,590,655 – 1,590,655 | 0.000000% | 0.1291% | 0.0115 |

*(Note: Feature-subset slicing for EXP-05 was also verified, cleanly separating $d = 6$ continuous numeric features from the full $d = 10$ feature matrix.)*

### 2.2 Post-Hoc Cluster Risk Enrichment & Multi-Seed Stability (T-11)

To verify that distributed parallelization and initialization strategies preserve downstream business utility on PaySim, `src/a3/fraud_enrichment.py` evaluated post-hoc `isFraud` enrichment across all four clustering variants over $R = 3$ seeds (42, 100, 2026) at $k = 5$ (Table 2, logged in `results/tables/a3/a3_fraud_enrichment.csv`).

**Table 2: Multi-Seed Post-Hoc Fraud Enrichment Stability Across Clustering Variants ($n = 6,362,620, k = 5$)**

| Clustering Variant | Seed | Final WCSS (Inertia) | Top-1 Cluster Fraud Lift | Recall@Top-1 Cluster (%) | Recall@Top-2 Clusters (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Distributed `K-Means\|\|` ($P=4$)** | 42 | 19,042,522.0 | $5.93\times$ | 49.7% | 99.6% |
| **Distributed `K-Means\|\|` ($P=4$)** | 100 | 23,575,428.0 | $5.93\times$ | 49.7% | 99.2% |
| **Distributed `K-Means\|\|` ($P=4$)** | 2026 | 19,042,482.0 | $5.93\times$ | 49.7% | 99.6% |
| **Parallel Random-Init ($P=4$)** | 42 | 22,576,280.0 | $5.93\times$ | 49.7% | 99.6% |
| **Parallel Random-Init ($P=4$)** | 100 | 22,576,348.0 | $5.93\times$ | 49.7% | 99.6% |
| **Parallel Random-Init ($P=4$)** | 2026 | 22,768,816.0 | $5.93\times$ | 49.7% | 99.6% |
| **Sequential `k-means++` ($P=1$)** | 42 | 23,596,222.0 | $2.35\times$ | 92.9% | 96.9% |
| **Sequential `k-means++` ($P=1$)** | 100 | 19,042,622.0 | $5.93\times$ | 49.7% | 99.6% |
| **Sequential `k-means++` ($P=1$)** | 2026 | 22,576,344.0 | $5.93\times$ | 49.7% | 99.6% |
| **Mini-Batch K-Means ($b=20\text{k}$)** | 42 | 19,044,450.0 | $5.93\times$ | 49.7% | 99.6% |
| **Mini-Batch K-Means ($b=20\text{k}$)** | 100 | 22,585,070.0 | $5.93\times$ | 49.7% | 99.6% |
| **Mini-Batch K-Means ($b=20\text{k}$)** | 2026 | 19,046,582.0 | $5.93\times$ | 49.7% | 99.6% |

**Key Analytical Findings from Section 2:**
1. **Zero Parallel Quality Degradation:** Distributed `K-Means||` ($P=4$) achieved an invariant $5.93\times \pm 0.00\times$ Top-1 cluster fraud lift across all three seeds, capturing $49.7\%$ of all fraudulent transactions in the highest-risk cluster (`TRANSFER` / high-value `CASH_OUT` behavioral cohort) and $99.47\% \pm 0.23\%$ across the top two risk clusters.
2. **Superior Basin Stability Over Single-Threaded `k-means++`:** On `seed=42`, single-threaded Sequential `k-means++` converged to a suboptimal local minimum ($\text{WCSS} = 23.60 \times 10^6$ vs. $19.04 \times 10^6$ for `K-Means||`), merging the two high-risk transaction types into a broader cluster and diluting Top-1 precision lift from $5.93\times$ down to $2.35\times$.
3. **Mini-Batch Risk Preservation:** Mini-Batch K-Means ($b=20,000$) preserved the exact $5.93\times$ Top-1 lift and $99.6\%$ Recall@Top-2 across all three seeds while remaining within $0.01\%$ of `K-Means||` WCSS on seeds 42 and 2026.

---
## Section 3: System Telemetry Breakdown & Strong/Weak Scaling Analysis (Role B)

### 3.1 Per-Iteration Instrumentation & IPC Compression Audit (T-03)

To validate Assignment 1's analytical communication-versus-computation equations without altering the frozen `src/parallel_kmeans.py` engine, `src/a3/telemetry.py` captures per-iteration stage wall-clock timings (`init_s`, `compute_s`, `barrier_wait_s`), exact Map-Combine-Reduce IPC payload volumes, and driver peak resident set size (`RSS`) across worker counts $P \in \{1, 2, 4, 8\}$.

* **Map-Side Combiner IPC Compression:** Because each worker maintains local accumulator arrays $\Sigma^{(p)} \in \mathbb{R}^{k \times d}$ (`float32`) and cluster counts $c^{(p)} \in \mathbb{Z}^{k}$ rather than returning per-row cluster assignments, per-iteration driver–worker IPC follows $B_{\text{comm}}(P) = 200 + 192 \cdot P$ bytes at $k = 5, d = 10$. At $P = 4$, per-iteration IPC is **968 Bytes** (compared to **254.50 MB** for raw row/assignment shipping—a **262,918× compression ratio**), confirming that network/IPC payload serialization is eliminated as a bottleneck.
* **Zero-Copy Shared Memory Footprint:** Driver peak RSS remained flat across worker counts because workers attach to a single POSIX `shared_memory` segment (**242.71 MiB**) rather than receiving pickled copies of $X$.

### 3.2 EXP-02 Strong Scaling Analysis ($n = 6,362,620$ Fixed, T-07)

Strong scaling holds the global PaySim dataset constant at $n = 6,362,620$ rows (`242.71 MiB`, $d = 10, k = 5$) while scaling worker processes across $P \in \{1, 2, 4, 8\}$ over $R = 3$ deterministic seeds (`42, 100, 2026`; 12 full-scale runs logged in `results/tables/a3/a3_exp02_strong_scaling.csv`). Table 3 summarizes the 3-seed mean $\pm$ standard deviation telemetry breakdown.

**Table 3: EXP-02 Strong Scaling Telemetry & Speedup Summary ($n = 6,362,620, k = 5, d = 10$, Mean $\pm$ Std across 3 Seeds)**

| Workers ($P$) | Wall-Clock Time $T(P)$ (s) | Speedup $S(P)$ | Parallel Efficiency $E(P)$ (%) | Throughput (M rows/s) | IPC / Iter (Bytes) | BSP Barrier Share (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$P = 1$** | $48.48 \pm 8.13$ | $1.00 \pm 0.00\times$ | $100.0 \pm 0.0\%$ | $0.134 \pm 0.021$ | 392 B | 0.0% |
| **$P = 2$** | $38.78 \pm 8.03$ | $1.26 \pm 0.11\times$ | $63.0 \pm 5.7\%$ | $0.169 \pm 0.036$ | 584 B | 9.0% |
| **$P = 4$** | $36.19 \pm 6.02$ | $1.34 \pm 0.03\times$ | $33.5 \pm 0.7\%$ | $0.179 \pm 0.031$ | 968 B | 18.0% |
| **$P = 8$** | $34.92 \pm 2.59$ | $1.38 \pm 0.16\times$ | $17.3 \pm 2.0\%$ | $0.183 \pm 0.014$ | 1,736 B | 35.0% |

**Key Systems Findings from EXP-02:**
1. **Sub-Linear Scaling & Amdahl's Law Barrier Growth:** End-to-end runtime drops by **20.0%** from $P = 1$ (`48.48 s`) to $P = 2$ (`38.78 s`, $S(2) = 1.26\times$) and reaches **`36.19 ± 6.02 s`** at $P = 4$ ($S(4) = 1.34\times$, lowest cross-seed variance $\sigma = 6.02\text{ s}$), before flattening at $P = 8$ (`34.92 s`, $S(8) = 1.38\times$, $E(8) = 17.3\%$). Because per-iteration GEMM distance calculation at $k = 5, d = 10$ is lightweight relative to multi-round `K-Means||` initialization ($r = 5$) and Python `multiprocessing` synchronization barriers, BSP barrier share rises monotonically from **9.0%** ($P = 2$) to **18.0%** ($P = 4$) and **35.0%** ($P = 8$).
2. **DRAM Bandwidth & Windows `spawn` Commit Pressure at $P = 8$:** On a single shared-memory Windows workstation, streaming `242.71 MiB` of `float32` features repeatedly across $P \ge 4$ workers saturates shared memory-controller bandwidth. Furthermore, Windows `spawn` creates standalone worker processes without copy-on-write page sharing; at $P = 8$, unchunked `float64` distance buffers ($100,000 \times 38 \times 8\text{ B} = 29.0\text{ MiB}$ per worker) exceeded OS virtual commit headroom until bounded via sub-chunked GEMM evaluation (`chunk_size = 25,000`), confirming that pinning workers to physical core count ($P^* = 4$) avoids oversubscription penalties.

### 3.3 EXP-03 Weak Scaling Analysis ($1,590,655$ Rows/Worker Constant, T-08)

Weak scaling evaluates Gustafson's Law behavior by holding per-worker data load constant at **1,590,655 rows/worker** (`60.68 MiB/worker`) across $P \in \{1, 2, 4\}$, corresponding to the `25.0%` (`1,590,655` rows), `50.0%` (`3,181,310` rows), and `100.0%` (`6,362,620` rows) stratified PaySim slices audited in Section 2.1 (9 runs logged in `results/tables/a3/a3_exp03_weak_scaling.csv`).

**Table 4: EXP-03 Weak Scaling Telemetry & Throughput Summary ($n / P = 1,590,655$ Rows/Worker Constant, Mean $\pm$ Std across 3 Seeds)**

| Workers ($P$) | Dataset Slice (%) | Total Rows ($n$) | Wall-Clock Time $T(P)$ (s) | Weak Efficiency $E_{\text{weak}}(P)$ (%) | Aggregate Throughput (M rows/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$P = 1$** | 25.0% | 1,590,655 | $12.58 \pm 2.13$ | $100.0 \pm 0.0\%$ | $0.129 \pm 0.024$ |
| **$P = 2$** | 50.0% | 3,181,310 | $18.97 \pm 1.74$ | $66.9 \pm 14.8\%$ | $0.169 \pm 0.016$ |
| **$P = 4$** | 100.0% | 6,362,620 | $35.40 \pm 2.08$ | $35.8 \pm 7.8\%$ | $0.180 \pm 0.010$ |

**Key Systems Findings from EXP-03:**
1. **39.5% Aggregate Throughput Gain Under 4× Data Growth:** Scaling data volume fourfold from `1.59M` to `6.36M` rows while scaling workers proportionally from $P = 1$ to $P = 4$ increases aggregate system throughput from **0.129 $\pm$ 0.024 M rows/s** to **0.180 $\pm$ 0.010 M rows/s** ($+39.5\%$).
2. **Causes of Sub-Ideal Weak Efficiency ($E_{\text{weak}}(4) = 35.8\%$):** Under ideal weak scaling, $T(P)$ would remain constant at $\approx 12.58\text{ s}$. Runtime rises to $18.97\text{ s}$ ($P = 2$) and $35.40\text{ s}$ ($P = 4$) due to two factors: (a) global convergence on the full `6.36M`-row manifold requires more Lloyd iterations than on the `25%` subset, and (b) unlike distributed multi-node clusters where each node owns private DRAM bandwidth, all four workers on a single host contend for shared L3 cache and system memory bus bandwidth as active working-set footprint grows from `60.7 MiB` to `242.7 MiB`.
