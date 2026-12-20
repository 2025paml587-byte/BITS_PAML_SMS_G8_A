Section 4: Empirical Scaling & Bottleneck Analysis

Author: Member 1 — Bhallamudi Venkata Srinivas Kiran (2025paml587)
Dataset: PaySim Mobile Money Transactions (n = 6,362,620, d = 10, k = 5, float32)
Figures Referenced: results/figures/speedup_curve.png, results/figures/bsp_sync_breakdown.png, results/figures/data_and_k_scaling.png

4.1 Experimental Setup & Telemetry Instrumentation

All scaling benchmarks were executed on the full preprocessed PaySim dataset (n = 6,362,620 rows, d = 10 engineered float32 features, contiguous memory footprint 242.71 MB) using our custom zero-copy multiprocessing.shared_memory implementation (ParallelKMeans with K-Means|| initialization: r = 5 oversampling rounds, \(\ell = 2k\), convergence tolerance 10⁻⁴). Each experiment configuration was evaluated across three deterministic random seeds (42, 100, 2026) using high-resolution perf_counter timers and psutil RSS memory probes to separate:
1. K-Means|| Initialization Time (init_time_s): Parallel distance cost evaluation, probabilistic oversampling across r = 5 rounds, and weighted k-means++ reduction.
2. Distributed Lloyd's Runtime (lloyd_time_s): Map–Combine–Reduce–Broadcast iterations until convergence.
3. Worker Compute vs. BSP Sync/IPC Overhead (worker_compute_time_s vs. sync_comm_overhead_s): Bottleneck worker compute time versus process-pool dispatch and Bulk Synchronous Parallel (BSP) barrier wait time.

4.2 Strong Scaling Analysis (P ∈ {1, 2, 4, 8} at n = 6.36M, k = 5)

To evaluate horizontal scalability at fixed problem size (n = 6,362,620 transactions, d = 10, k = 5), we measured wall-clock runtime, speedup S(P) = T(1)/T(P), and parallel efficiency E(P) = S(P)/P across P ∈ {1, 2, 4, 8} worker processes over three random seeds (42, 100, 2026, results/tables/strong_scaling.csv):

Workers (P)	Init Time (s)	Lloyd Time (s)	Total Wall-Clock Time (s)	Speedup S(P)	Parallel Efficiency E(P)
P = 1
	46.68 ± 3.21 s	12.83 ± 4.46 s	59.71 ± 6.97 s	1.00×	100.0%
P = 2
	26.11 ± 4.55 s	5.35 ± 1.62 s	31.64 ± 5.17 s	1.90×	95.0%
P = 4
	19.01 ± 1.28 s	3.19 ± 0.57 s	22.43 ± 1.76 s	2.66×	66.4%
P = 8
	13.02 ± 1.12 s	2.80 ± 1.10 s	16.20 ± 1.28 s	3.68×	46.0%

Key Empirical Observations:
1. Near-Linear Scaling Up to Physical Cores: Moving from P = 1 to P = 2 delivers a 1.90× speedup (95.0% parallel efficiency), and P = 4 reduces total runtime from 59.71 s down to 22.43 s (2.66× speedup, 66.4% efficiency), with Lloyd refinement time dropping by 4.02× (12.83 s → 3.19 s).
2. Sub-Linear Tail at P = 8 (Amdahl's Law & Barrier Ceiling): Scaling to P = 8 further reduces total runtime to 16.20 s (3.68× speedup, 46.0% efficiency). The efficiency drop beyond P = 4 stems from three factors: (a) logical hyperthread sharing vs. physical CPU cores, (b) driver-side serial reduction (km_reduce weighted k-means++ on the candidate pool), and (c) fixed Bulk Synchronous Parallel (BSP) barrier latency across 11 K-Means|| synchronization rounds plus Lloyd iterations.


4.3 Data Volume Scaling (n = 1.59M → 6.36M at P = 4, k = 5)

To verify linear \(O(n \cdot k \cdot d)\) complexity and memory stability without array duplication, we benchmarked dataset fractions \(\{25\%, 50\%, 75\%, 100\%\}\) across P = 4 workers (results/tables/data_scaling.csv):

Data Fraction	Rows (n)	Matrix Footprint (float32)	Total Wall-Clock Time (s)	Lloyd Time / Iter (ms)	Throughput (M rows/s)	BSP Barrier Share (%)	Peak RSS RAM (MB)
25%
	1,590,655	60.68 MB	16.69 ± 3.79 s	429.5 ms	3.70 M/s	42.9%	305.9 MB
50%
	3,181,310	121.36 MB	21.90 ± 0.08 s	834.2 ms	3.87 M/s	21.5%	278.9 MB
75%
	4,771,965	182.04 MB	32.22 ± 2.50 s	1,199.5 ms	4.00 M/s	16.1%	264.7 MB
100%
	6,362,620	242.71 MB	42.35 ± 1.46 s	1,625.2 ms	3.92 M/s	14.1%	292.1 MB

Key Empirical Findings:
1. Linear O(n) Compute Scaling: Per-iteration Lloyd runtime increases proportionally with row count (429.5 ms → 834.2 ms → 1,199.5 ms → 1,625.2 ms), maintaining a steady throughput of 3.70–4.00 million rows/sec across all dataset sizes.
2. Barrier Amortization at Full Scale: At 25% scale (1.59M rows), fixed worker pool startup and BSP synchronization latency (2α per barrier) represent 42.9% of total wall time. At 100% scale (6.36M rows), local Euclidean distance compute dominates and barrier share drops to 14.1%.
3. Zero-Copy Shared-Memory Efficiency: Peak RSS memory remains flat at ~265–306 MB across all fractions—confirming that multiprocessing.shared_memory avoids P-way replication of the 242.71 MB feature matrix (saving 3 × 242.71 MB ≈ 728 MB of worker RAM).

4.4 Cluster Count (k) Sensitivity & Bottleneck Validation (n = 6.36M, P = 4)

Sweeping \(k \in \{2, 5, 8\}\) on the full 6.36M-row dataset isolates the compute-to-synchronization ratio predicted by our Assignment 1 α–β cost model (results/tables/k_sweep.csv):

Clusters (k)	Total Wall-Clock Time (s)	Lloyd Time / Iter (ms)	Throughput (M rows/s)	BSP Barrier Share (%)	Speedup vs. P=1	Parallel Efficiency (%)
k = 2
	24.74 ± 3.65 s	1,230.4 ms	5.18 M/s	20.8%	1.74×	43.4%
k = 5
	39.15 ± 4.08 s	1,491.1 ms	4.27 M/s	13.3%	1.75×	43.7%
k = 8
	59.33 ± 12.51 s	1,721.2 ms	3.70 M/s	8.7%	1.48×	37.0%

Bottleneck Validation (Comparing Assignment 1 Model vs. Empirical Measurements):
• Bandwidth Is Non-Limiting: Local map-side combiners compress worker-to-driver updates to compact \((S_{i,c}, N_{i,c})\) arrays (1,760 B in float64 / 880 B in float32 vs. 242.71 MB raw matrix—a >289,000× payload reduction), confirming that IPC data transfer bandwidth is negligible.
• Primary Bottlenecks — Compute + BSP Barrier / IPC Overhead: As k grows from 2 → 8, per-iteration compute \(O(n \cdot k \cdot d)\) increases 4× while fixed synchronization overhead stays near ~4.3–6.8 s, driving BSP barrier share down from 20.8% (k=2) to 8.7% (k=8). At the same time, end-to-end multi-worker speedup on a single Windows workstation (1.48×–1.75× at P=4) is constrained by Windows spawn process startup, NumPy BLAS thread contention across worker processes, and 11 global BSP barriers during K-Means|| initialization (r=5 rounds).

Section 5: Validation of Assignment 1 Hypotheses



| Hypothesis | Assignment 1 Quantitative Prediction | Empirical Assignment 2 Measurement | Verdict |
| :--- | :--- | :--- | :--- |
| **Hypothesis 1 — Initialization quality and iteration reduction** | `K-Means||` ($r = 5$, $\ell = 10$) is predicted to cut Lloyd iterations by $\ge 30\%$ vs. random initialization and finish within $\le 2\%$ of sequential `K-Means++` inertia. | Verified across 3 seeds in [Member 4's algorithm comparison](M4_Algorithm_Quality_and_Fraud_Section.md#62-full-scale-comparison) (`results/tables/baselines_cmp.csv`). | **See Section 6.2** |
| **Hypothesis 2 — Mini-Batch throughput and inertia trade-off** | Mini-Batch K-Means ($b = 20,000$) is predicted to reduce fit time by $\ge 55\%$ vs. full-batch distributed Lloyd's with $< 5\%$ inertia degradation. | Verified across 3 seeds in [Member 4's algorithm comparison](M4_Algorithm_Quality_and_Fraud_Section.md#62-full-scale-comparison) (`results/tables/baselines_cmp.csv`). | **See Section 6.2** |
| **Hypothesis 3 — Horizontal Scaling Efficiency & BSP Barrier Overhead** | Scaling from $P = 1 \to 4$ at higher workload ($k=8$) achieves speedup $\ge 3.0\times$ (efficiency $\ge 75\%$), whereas lightweight workload ($k=2$) yields speedup $< 2.3\times$ due to fixed BSP barrier latency ($2\alpha$ per round). | **Barrier Trend Confirmed, Speedup Ceiling Identified:** Fixed BSP barrier share dropped sharply from **20.8%** ($k=2$) to **8.7%** ($k=8$), and $k=2$ speedup was **1.74×** ($< 2.3\times$) as predicted. However, single-node Windows `spawn` IPC and BLAS thread contention capped $k=8$ speedup at **1.48×** (and expanded candidate pool size $\ell = 2k = 16$ across $r=5$ rounds). | **Partially Supported** |