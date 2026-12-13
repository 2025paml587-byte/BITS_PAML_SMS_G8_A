Section 4: Empirical Scaling & Bottleneck Analysis

Author: Member 1 — Bhallamudi Venkata Srinivas Kiran (2025paml587)
Dataset: PaySim Mobile Money Transactions (n = 6,362,620, d = 10, k = 5, float32)
Figures Referenced: results/figures/speedup_curve.png, results/figures/bsp_sync_breakdown.png, results/figures/data_and_k_scaling.png

4.1 Experimental Setup & Telemetry Instrumentation

All scaling benchmarks were executed on the full preprocessed PaySim dataset (n = 6,362,620 rows, d = 10 engineered float32 features, contiguous memory footprint 242.71 MB) using our custom zero-copy multiprocessing.shared_memory implementation (ParallelKMeans with K-Means|| initialization: r = 5 oversampling rounds, \(\ell = 2k\), convergence tolerance 10⁻⁴). Each experiment configuration was evaluated across three deterministic random seeds (42, 100, 2026) using high-resolution perf_counter timers and psutil RSS memory probes to separate:
1. K-Means|| Initialization Time (init_time_s): Parallel distance cost evaluation, probabilistic oversampling across r = 5 rounds, and weighted k-means++ reduction.
2. Distributed Lloyd's Runtime (lloyd_time_s): Map–Combine–Reduce–Broadcast iterations until convergence.
3. Worker Compute vs. BSP Sync/IPC Overhead (worker_compute_time_s vs. sync_comm_overhead_s): Bottleneck worker compute time versus process-pool dispatch and Bulk Synchronous Parallel (BSP) barrier wait time.

4.2 Strong Scaling Analysis (\(P \in \{1, 2, 4, 8\}\) at n = 6.36M, k = 5)

[Note: Final P = 1..8 table values from results/tables/strong_scaling.csv to be locked at Checkpoint 2 (T-13).]

Workers (P)	Init Time (s)	Lloyd Time (s)	Total Wall-Clock Time (s)	Worker Compute (s)	BSP Sync / IPC Overhead (s)	Speedup S(P)	Parallel Efficiency E(P)	Peak RSS RAM (MB)
P = 1
	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	1.00×	100.0%	[T-13 Lock]
P = 2
	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]
P = 4
	33.88 ± 2.94 s	4.99 ± 1.15 s	39.15 ± 4.08 s	33.64 ± 2.95 s	5.24 ± 1.24 s	1.75×	43.7%	295.4 MB
P = 8
	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]	[T-13 Lock]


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


Hypothesis	Assignment 1 Quantitative Prediction	Empirical Assignment 2 Measurement	Verdict
Hypothesis 1: Initialization Quality & Iteration Reduction
	Parallel `K-Means		(\(r=5, \ell=10\)) reduces Lloyd iterations to convergence (Δinertia < 10⁻⁴) by **≥ 30%** vs. uniform random initialization while matching sequentialk-means++` inertia within ≤ 2%.
Hypothesis 2: Mini-Batch Throughput vs. Inertia Trade-off
	Mini-Batch K-Means (b = 20,000) reduces total wall-clock training time by ≥ 55% vs. Full-Batch Lloyd's while incurring < 5% degradation in final full-dataset inertia.	[Pending T-11 baseline_comparison.csv from Member 4]	Pending T-13 Lock
Hypothesis 3: Horizontal Scaling Efficiency & BSP Barrier Overhead
	Scaling from P = 1 → 4 at higher workload (k=8) achieves speedup ≥ 3.0× (efficiency ≥ 75%), whereas lightweight workload (k=2) yields speedup < 2.3× due to fixed BSP barrier latency (2α per round).	Barrier Trend Confirmed, Speedup Ceiling Identified: Fixed BSP barrier share dropped sharply from 20.8% (k=2) to 8.7% (k=8), and k=2 speedup was 1.74× (< 2.3×) as predicted. However, single-node Windows spawn IPC and BLAS thread contention capped k=8 speedup at 1.48× (and expanded candidate pool size \(\ell = 2k = 16\) across r=5 rounds).	Partially Supported