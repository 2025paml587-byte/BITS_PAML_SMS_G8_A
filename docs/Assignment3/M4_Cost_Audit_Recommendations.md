# Assignment 3 — Sections 5–6: Cost model and recommendations

**Chetan Raghav (2025paml605), Role D**

## 5. Cost-model audit

Assignment 1 used the model `T_comp = gamma * n*k*d/P`, with `gamma = 1e-9 s/op`, and `T_comm = 2*alpha + beta*M`, where `alpha = 1 ms` and `beta = 1e-9 s/byte`. Its numeric message model was `M = 8*P*k*(2*d+1)`. At the locked PaySim configuration (`n=6,362,620`, `k=5`, `d=10`, `P=4`), this predicts 79.53 ms computation and 2.00336 ms communication per Lloyd iteration. The analytical model predicts a computation-dominated workload (about 97.5% of the combined modeled stage time).

The frozen A2 implementation uses float64 centroid broadcasts and local sums, int64 counts and an extra float64 inertia per worker. Its numeric accounting is therefore `M_engine = P*(16*k*d + 8*k + 8)`. At P=4 the engine counts 3,392 bytes per iteration, 32 more than the A1 prediction. At 968 bytes, the Role B logged proxy is 2,424 bytes below this engine counter. Neither counter measures Python pickle framing or OS transport overhead. The 242.71 MiB float32 input matrix is shared and does not traverse the task queue on each iteration.

The supplied EXP-02 results show the full end-to-end wall time decreasing from 48.48 ± 8.13 s at P=1 to 36.19 ± 6.02 s at P=4 (1.34 ± 0.03× speedup, 33.5% efficiency), and 34.92 ± 2.59 s at P=8 (1.39 ± 0.16×, 17.31% efficiency). EXP-03 weak efficiency falls from 100% at P=1 to 66.94 ± 14.79% at P=2 and 35.83 ± 7.84% at P=4. This supports a diminishing-return regime on the measured workstation. The Role B stage split apportions some timings from overall iteration wall time, so a regression of these figures cannot establish independently measured alpha and beta or isolate actual barrier wait. The audit reports those values as descriptive estimates and retains the A1 predictions separately.

EXP-05 evaluates k in {2,5,8,12}, d in {6,10}, P in {1,4}, and seeds {42,100,2026} on the complete cached PaySim matrix. The numeric-only d=6 view is taken from the first six continuous features. The 48 per-seed runs produce paired speedups, sample standard deviations, observed Lloyd seconds per iteration, model predictions, and engine byte counts. Refer to `results/tables/a3/a3_exp05_summary.csv` and `a3_exp05_crossover.csv` for the empirical workload crossover; the tested grid can only bracket a threshold if speedup crosses 1.

| Features d | Clusters k | P=4 time (s), mean ± SD | Paired speedup, mean ± SD |
|---:|---:|---:|---:|
| 6 | 2 | 14.80 ± 2.69 | 1.777 ± 0.347 |
| 6 | 5 | 17.32 ± 0.71 | 2.267 ± 0.186 |
| 6 | 8 | 27.24 ± 4.95 | 2.333 ± 0.534 |
| 6 | 12 | 34.59 ± 2.71 | 2.567 ± 0.024 |
| 10 | 2 | 10.61 ± 1.07 | 2.333 ± 0.166 |
| 10 | 5 | 16.85 ± 1.08 | 2.286 ± 0.120 |
| 10 | 8 | 25.70 ± 4.39 | 2.042 ± 0.310 |
| 10 | 12 | 32.87 ± 3.52 | 2.325 ± 0.286 |

The four-worker mean speedup exceeds 1 throughout the tested grid: the smallest observed workload, n*k*d = 76,351,440, already benefits from parallelism, so the single-worker crossover lies outside this grid if a crossover exists. A1's absolute Lloyd times underestimate the P=4 observed Lloyd times by factors of 4.54–23.11 across the eight configurations. The ratio declines with increasing workload, consistent with overhead amortization. The non-monotonic ten-feature speedups demonstrate that initialization, convergence, process overhead and data geometry matter in addition to n*k*d/P. The reported measurements are specific to the Role D execution host.

### Hypothesis verdicts

The original A1 H1 requires at least 30% fewer iterations than random initialization and WCSS within 2% of sequential k-means++; H2 requires at least 55% lower training time for distributed mini-batch with less than 5% inertia degradation; H3 requires P=4 speedup at least 3× for k=8,d=10 and under 2.3× for k=2,d=10. H3 is **refuted**: the three-seed paired mean speedups were 2.042× at k=8 and 2.333× at k=2. `a3_hypothesis_verdicts.csv` records evidence and the current verdicts. Role A's fraud-enrichment table supplies preliminary WCSS and timing evidence, but the random-init iteration counts are absent and its mini-batch baseline is sklearn rather than distributed P=4. The controlled Role C experiments are needed to close H1 and H2.

## 6. Recommendations

- Use P=4 as the initial deployment configuration on the workstation from EXP-02. Doubling to eight workers yields approximately 1.27 seconds lower mean duration but nearly halves parallel efficiency. Test worker affinity and BLAS thread limits on the target host before choosing P.
- Keep the shared float32 input matrix and the map-side combiner. Using 3,392 bytes of engine-accounted numeric messages instead of shipping 254,504,800 bytes of float32 rows each iteration reduces numeric movement by roughly 75,031×, excluding serialization overhead.
- Use k-means|| with five oversampling rounds, 2k candidate oversampling, tolerance 1e-4, and bounded distance chunks. Benchmark random and k-means++ initialization when convergence quality or time is sensitive to the seed.
- Prefer the fastest independently measured configuration that meets the inertia and fraud-enrichment requirements for the actual deployment workload. A smaller cluster count or feature set may make process startup disproportionately expensive. The observed EXP-05 grid provides the operational comparison, while the A1 analytical crossover assumes network and compute constants that differ from shared-memory execution.

AI-assisted implementation and writing were used in this contribution. The measured results must be checked against the generated CSVs and the frozen engine before final report compilation.
