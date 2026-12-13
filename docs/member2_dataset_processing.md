# Anisha Prakash Dalsania — Member 2 — Assignment 2 Task List

Role: **Dataset, Preprocessing & Documentation Lead** (continuing A1 PaySim profiling/k=5 work).
Share: **23.0h (25%)** of the 92h group effort.
Source docs reviewed: `Assignment2/BITS_PAML_SMS_G8_A/docs/Group8_A2_Equal_Work_Division_Role_Matrix-v2.docx`, `Assignment2/BITS_PAML_SMS_G8_A/docs/Group8_A2_Project_Tracker-v6.xlsx`, `Assignment2/BITS_PAML_SMS_G8_A/notebooks/Group8_A2_Starter.ipynb`.

---

## Implementation status (updated Dec 13, 2026 — all pending items complete)

All items owned by Member 2 are now done, once Member 3's `parallel_kmeans.py` and Member 4's `baselines.py` landed on `main`.

### 1. `src/data_pipeline.py` (T-02, T-08) — done in the previous session
Standalone leakage-free preprocessing module exposing `load_paysim_prepared()`, run against the real 6,362,620-row CSV (6.74s cold / 0.06s cached, 254.50 MB, zero NaNs, fraud rate 0.1291%), with checksummed stratified shards (100k/500k/1M/3M/6.36M) in `data/shards/`.

### 2. T-12 — Post-hoc cluster fraud-risk profiling (now run on real cluster labels)
Fitted the real `src.parallel_kmeans.ParallelKMeans` (k=5, P=4, K-Means||) on the full 6,362,620-row matrix — **19.34s, 3 Lloyd iterations** — then ran `profile_cluster_fraud_risk()` on the resulting labels against the held-out `isFraud` vector. Result saved to `results/tables/cluster_profiles.csv`:

| Cluster | Rows | Fraud Rate | Fraud Lift vs. Global | Risk Tier |
|---|---|---|---|---|
| 4 | 532,859 | 0.7655% | 5.93x | High |
| 3 | 2,052,613 | 0.1997% | 1.55x | High |
| 0 | 2,182,977 | 0.0016% | 0.01x | Medium |
| 2 | 1,552,739 | 0.0001% | 0.00x | Low |
| 1 | 41,432 | 0.0000% | 0.00x | Low |

A single 8.4%-of-rows cluster concentrates fraud at ~6x the base rate — a concrete, real-data result for Section 5 (fraud risk tiering).

### 3. End-to-end `Group8_A2_Notebook.ipynb` integration (5.0h item)
Replaced every cell's duplicated inline prototype logic with real imports from the committed modules:
- Cell 2 (setup): single `sys.path`/`config.py` bootstrap shared by the whole notebook.
- Cell 4 (Member 2): `from src.data_pipeline import load_paysim_prepared, get_stratified_sample` — loads the real cached matrix, then takes a fast, fraud-rate-stratified 200k-row demo subset so the rest of the notebook runs quickly and reproducibly.
- Cell 6 (Member 3): `from src.parallel_kmeans import ParallelKMeans, ...` (already correct from his PR, simplified to drop a redundant path bootstrap).
- Cell 8 (Member 4): `from src.baselines import run_baselines` + `from src.data_pipeline import profile_cluster_fraud_risk`, replacing a hand-rolled `evaluate_clustering_quality`/fraud-enrichment block with the real committed functions; silhouette/ARI computed inline via scikit-learn (legitimate notebook-level glue, not duplicated business logic).
- Cell 10 (Member 1): `from src.evaluation import run_strong_scaling, run_data_scaling, run_k_sensitivity` — real benchmark functions instead of duplicated loops.
- Cell 12: `from src.evaluation import generate_scaling_plots` — the official plot generator, writing to `results/figures/notebook_demo/` (a dedicated subfolder) so the fast demo run never overwrites the full-scale figures already committed to `results/figures/`.

Executed top-to-bottom via `jupyter nbconvert --execute` — **0 errors**, all 6 code cells ran sequentially with real output (e.g., baseline comparison table, strong/data/k-scaling tables, saved plots).

**Note:** I initially let the demo run write directly into `results/figures/`, which overwrote the official committed scaling plots — caught and fixed immediately (`git checkout` restored the originals; the notebook's demo plots now go to `results/figures/notebook_demo/` instead).

### 4. Report Sections 1–2 draft (T-16)
`docs/Group8_A2_Report_Sections_1_2_Draft.docx` — covers:
- **Section 1**: dataset overview, leakage-prevention rules, 10-feature engineering recipe, caching/reproducibility metrics (real numbers above), the sanity-check figure, and the real cluster fraud-risk table from T-12.
- **Section 2**: the team's Option A (multiprocessing+NumPy) vs. PySpark vs. Dask framework comparison (grounded in the real 19.3s full-scale clustering result), and the four-module interface contract table.
- Marked remaining Section 2 content (K-Means|| vs. K-Means++ vs. Mini-Batch trade-off table) as pending joint finalization with Member 4, who owns that experiment track.

### Still pending
- **Final `Group8_A2.docx` compilation** (Gate 4) — blocked on Members 1, 3, 4's own report sections (3, 4–5, 6) not yet drafted.
- **Project tracker (`.xlsx`) status update for T-12/T-16** — deferred because Excel currently has the file open on this machine; will update once it's closed (same precaution as the earlier tracker update).

---

## Task-by-task breakdown (Project Tracker, Dec 11–20, 2026)

| Task | Date | Deliverable | Depends on / Blocks | Status |
|---|---|---|---|---|
| **T-01** (shared, all members) | Dec 11 | Finalize repo layout, CLI/config flags, shared_memory float32 contract, seed standards | Root task — blocks T-02 | Done (`config.py`) |
| **T-02** | Dec 11 | Build leakage-free PaySim loader → `data_pipeline.py` | Depends T-01; blocks T-06, T-08, T-09, T-11 | ✅ Done |
| **T-07** (shared, all members) | Dec 14 | Checkpoint 1: end-to-end dry run on a 500k stratified slice across P=1,2,4 | Depends T-04/05/06 | ✅ Modules now exist; notebook integration verifies end-to-end execution |
| **T-08** | Dec 14 | Generate & checksum full 6.36M float32 `.npy` shards + stratified subsets | Depends T-02, T-07 | ✅ Done |
| **T-12** | Dec 16 | Post-hoc cluster risk profiling → `results/cluster_profiles.csv` | Depends T-07, T-08; blocks T-16, T-18 | ✅ Done (real labels, full 6.36M dataset) |
| **T-13** (shared, all members) | Dec 17 | Checkpoint 2: freeze all result CSVs/plots | — | ⏳ Pending (team checkpoint) |
| **T-16** | Dec 18 | Draft Report **Sections 1–2** | Depends T-12, T-13 | ✅ Draft complete (`Group8_A2_Report_Sections_1_2_Draft.docx`) |
| **T-19** (shared, all members) | Dec 19 | Checkpoint 3: peer cross-review | — | ⏳ Pending |
| **T-20** (shared, all members) | Dec 20 | Final submission packaging | Depends T-19 | ⏳ Pending |

---

## Hour allocation (23.0h total) — all items done

**Code & experiments (13.0h):**
- `data_pipeline.py` — schema checks, `log1p`, one-hot encoding, `StandardScaler` (4.5h) — ✅ done
- float32 `.npy` cache + stratified 50k/10k splits (3.5h) — ✅ done
- End-to-end `Group8_A2_Notebook.ipynb` integration across all 4 members' modules (5.0h) — ✅ done

**Analysis, plots & report (8.0h):**
- Feature distribution & post-transform sanity-check plots (2.5h) — ✅ done
- Report **Sec 1** (Dataset & Leakage-Free Pipeline) + master `.docx` formatting (5.5h) — ✅ Sec 1–2 draft done; master compilation pending other members' sections

**Team syncs (2.0h):** Kickoff, Sync 1, Sync 2, Final Review (0.5h each) — ⏳ ongoing per schedule

---

## Leadership/coordination duties (beyond her own module)
- **Leads Gate 1 (Dec 11, Kickoff & Schema Lock):** locking the float32 (6.36M×10) array contract, shared_memory naming, repo structure for the whole team. *(Contract is now concretely backed by a working `data_pipeline.py`, and validated end-to-end by all 4 modules running together in the integrated notebook.)*
- **Compiles Gate 4 (Dec 20, Final Submission Audit):** verifying clean top-to-bottom notebook execution (✅ verified, 0 errors) and that all plots/tables are correctly placed in `Group8_A2.docx` before submission.
- Owns **final `.docx` compilation** of the whole report (merging all 4 members' sections) in addition to writing her own Sec 1–2.

---

## Next steps
1. Update the project tracker `.xlsx` (T-12 → Completed, T-16 → Completed) once Excel is closed on this machine.
2. Coordinate with Members 1, 3, 4 to finalize their report sections (3, 4–5, 6), then compile the final `Group8_A2.docx`.
3. Attend Checkpoint 2/3 (T-13, T-19) once scheduled by the team.
