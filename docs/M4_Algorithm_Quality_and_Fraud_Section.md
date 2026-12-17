# Section 6 — Algorithm comparison, clustering quality, and fraud risk

Chetan Raghav (2025paml605) · Group 8 · Assignment 2

## 6.1 Experimental setup and algorithm trade-offs

All four methods fit the same 6,362,620 PaySim transactions with ten standardized float32 features and five clusters. The feature matrix follows the team's preprocessing contract. The CSV was read in chunks on the benchmark machine to fit the global scaler without loading the raw table into memory. Account IDs and fraud flags were excluded from the features. The 8,213 positive `isFraud` labels were aligned with the rows and used only after fitting. Every method ran with seeds 42, 100, and 2026 on the same Linux workstation with an Intel Core i3-3110M (two physical cores, four logical CPUs).

| Method | Execution | Trade-off |
| --- | --- | --- |
| Sequential K-Means++ | One native thread, one initialization, full-batch Lloyd updates | D² seeding is sequential across centers. The scikit-learn fit provides a full-batch reference. |
| Mini-Batch K-Means | One native thread, batches of 20,000 rows | Smaller stochastic updates shorten training. Different seeds can lead to partitions with different WCSS. |
| Parallel random initialization | Four shared-memory workers, uniformly sampled initial rows, full-batch Lloyd updates | Low initialization cost. The resulting centers can take more Lloyd iterations to converge. |
| Parallel K-Means\|\| | Four shared-memory workers, five oversampling rounds with factor 10, weighted reduction, full-batch Lloyd updates | Oversampling adds passes over the data and can provide better initial centers for Lloyd refinement. |

Fit time includes initialization and final label assignment. The parallel fits also include process and shared-memory setup. Inertia is the full-data within-cluster sum of squared distances to the returned centroids, recomputed in float64 chunks. Silhouette and Davies–Bouldin use a seeded, cluster-stratified sample of 10,000 rows for each fit. Adjusted Rand Index (ARI) uses all fitted labels and is invariant to permutations of cluster IDs. Mini-Batch iteration counts are scikit-learn's nominal epochs. The H1 comparison uses the two parallel methods' Lloyd iteration counts.

[Full comparison data](../results/tables/baselines_cmp.csv) · [Experiment runner](../scripts/run_m4_quality.py)

## 6.2 Full-scale comparison

The table reports means and sample standard deviations across the three seeds. The figure uses the same standard deviations as error bars. ARI compares each method with the four-worker K-Means|| result from the same seed.

| Method | Workers | Fit time (s) | Inertia (millions) | Silhouette | Davies–Bouldin | ARI vs. parallel K-Means\|\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential K-Means++ | 1 | 7.70 ± 0.54 | 21.741 ± 2.389 | 0.4119 ± 0.0487 | 0.925 ± 0.137 | 0.752 ± 0.076 |
| Mini-Batch | 1 | 1.09 ± 0.46 | 20.222 ± 2.040 | 0.4413 ± 0.0224 | 0.860 ± 0.146 | 0.861 ± 0.232 |
| Parallel random init | 4 | 16.37 ± 2.85 | 22.640 ± 0.111 | 0.4184 ± 0.0039 | 1.021 ± 0.018 | 0.725 ± 0.115 |
| Parallel K-Means\|\| | 4 | 29.31 ± 2.82 | 20.553 ± 2.617 | 0.4359 ± 0.0340 | 0.886 ± 0.198 | 1.000 ± 0.000 |

| Seed | H1 Lloyd iteration reduction vs. random | H1 inertia change vs. sequential | H2 Mini-Batch fit-time reduction | H2 Mini-Batch inertia change |
| --- | ---: | ---: | ---: | ---: |
| 42 | 80.0% | -19.31% | 98.0% | +0.01% |
| 100 | 75.0% | +23.79% | 94.1% | -4.23% |
| 2026 | 60.0% | -15.66% | 96.4% | +0.00% |

**H1 was partially supported.** Parallel K-Means|| cut Lloyd iterations by 60–80% relative to random initialization. The absolute inertia difference against sequential K-Means++ was within 2% for 0 of 3 seeds. Seed 100 finished with 23.79% higher inertia than sequential K-Means++. The lower inertia in the other seeds is beneficial and falls outside the literal ±2% equivalence band.

**The planned Mini-Batch baseline met both H2 numeric thresholds in 3 of 3 seeds.** The comparison reference is the four-worker full-batch K-Means|| fit. Assignment 1's H2 specifies a four-worker distributed Mini-Batch implementation. This experiment evaluates the role matrix's single-thread scikit-learn baseline, so the distributed H2 prediction remains untested. [Assignment 1 hypotheses](Group8_A1.docx)

[Algorithm trade-off figure](../results/figures/quality_algorithm_tradeoffs.png)

## 6.3 Stability across worker counts

K-Means|| was fitted with 1, 2, 4, and 8 workers for every seed. Of the 18 within-seed worker pairs, 15 exceeded the tracker target of ARI > 0.99. The lowest ARI was 0.8024 at seed 100 for 4 vs. 8 workers. The table shows the one-worker reference contrasts.

| Seed | P=1 vs. P=2 | P=1 vs. P=4 | P=1 vs. P=8 |
| --- | ---: | ---: | ---: |
| 42 | 0.9994 | 0.9982 | 0.9981 |
| 100 | 0.9990 | 0.8032 | 0.9978 |
| 2026 | 0.9976 | 0.9979 | 0.9999 |

The engine draws oversampling random numbers per shard, so changing the worker partition can change the candidate pool and final assignments even with a fixed seed. The tagged Checkpoint 1 script uses synthetic data. On the real stratified 500,000-row slice, the merged engine gave ARI 0.99998 at P=1 vs. P=2 and 0.79073 at P=1 vs. P=4. The eight-worker runs use more worker processes than the workstation has logical CPUs. [Full worker-pair results](../results/tables/worker_stability.csv) · [Engine implementation](../src/parallel_kmeans.py) · [Tagged dry-run script](../scripts/checkpoint1_dryrun.py)

## 6.4 Post-hoc fraud enrichment and anomaly scores

The four-worker K-Means|| fit at seed 42 is the reference for risk and anomaly analysis. The overall fraud rate is 0.1291%. A cluster's lift is its fraud rate divided by that overall rate. Low and medium tiers end at the 33rd and 67th percentiles of observed cluster lift, respectively. Cluster 4 concentrated 4,079 frauds among 532,859 rows, a lift of 5.93×. The high-tier clusters cover 40.6% of transactions and 99.6% of labeled fraud cases.

| Cluster | Rows | Fraud cases | Fraud rate | Lift | Tier |
| --- | ---: | ---: | ---: | ---: | --- |
| 4 | 532,859 | 4,079 | 0.7655% | 5.930× | High |
| 3 | 2,052,613 | 4,099 | 0.1997% | 1.547× | High |
| 0 | 2,182,977 | 34 | 0.0016% | 0.012× | Medium |
| 2 | 1,552,739 | 1 | 0.0001% | <0.001× | Low |
| 1 | 41,432 | 0 | 0.0000% | 0.000× | Low |

Two unsupervised scores were compared. The first uses Euclidean distance to the assigned centroid. The second adds standardized distance and standardized rarity, where rarity is log(total rows / cluster rows). Rows were ranked by score at the 95th, 99th, and 99.9th percentile alert budgets, resolving tied scores by source row order. Fraud labels were consulted after ranking. Average precision (AP) summarizes the full precision–recall curve.

| Score | Cutoff | Alerts | Precision | Fraud recall | F1 | AP | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Centroid distance | 95th | 318,131 | 1.87% | 72.47% | 0.0365 | 0.0814 | 0.9249 |
| Centroid distance | 99th | 63,626 | 5.81% | 45.03% | 0.1030 | 0.0814 | 0.9249 |
| Centroid distance | 99.9th | 6,363 | 18.65% | 14.45% | 0.1629 | 0.0814 | 0.9249 |
| Distance + rarity | 95th | 318,131 | 1.55% | 60.11% | 0.0303 | 0.0267 | 0.8911 |
| Distance + rarity | 99th | 63,626 | 6.47% | 50.13% | 0.1146 | 0.0267 | 0.8911 |
| Distance + rarity | 99.9th | 6,363 | 0.79% | 0.61% | 0.0069 | 0.0267 | 0.8911 |

The higher AP was 0.0814 for centroid distance, against a random-ranking reference of 0.0013 from fraud prevalence. These scores describe retrospective performance on the fitted PaySim transactions. Validation on future data would be needed to estimate operational detection performance.

[Per-method fraud profiles](../results/tables/baseline_fraud_profiles.csv) · [Fraud lift figure](../results/figures/quality_cluster_fraud_lift.png) · [Anomaly metrics](../results/tables/anomaly_quality.csv) · [Precision–recall figure](../results/figures/quality_anomaly_precision_recall.png)
