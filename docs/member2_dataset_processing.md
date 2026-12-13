# Anisha Prakash Dalsania — Member 2 — Assignment 2 Task List

Role: **Dataset, Preprocessing & Documentation Lead** (continuing A1 PaySim profiling/k=5 work).
Share: **23.0h (25%)** of the 92h group effort.
Source docs reviewed: `Assignment2/BITS_PAML_SMS_G8_A/docs/Group8_A2_Equal_Work_Division_Role_Matrix-v2.docx`, `Assignment2/BITS_PAML_SMS_G8_A/docs/Group8_A2_Project_Tracker-v6.xlsx`, `Assignment2/BITS_PAML_SMS_G8_A/notebooks/Group8_A2_Starter.ipynb`.

---

## Implementation status (updated Dec 13, 2026)

### What was built
`src/data_pipeline.py` was created as a standalone module (previously the logic only existed inline in the shared starter notebook). It implements the exact interface contract Members 1/3/4 depend on (`load_paysim_prepared()`), matching the shared `config.py` schema (`DROP_COLS`, `LOG1P_COLS`, `ALL_FEATURE_NAMES`, `PROCESSED_X_NPY`, etc.) so no parameter drift exists between modules.

| Function | Purpose | Tracker Task |
|---|---|---|
| `load_paysim_prepared()` | Public interface: returns `(X, y_fraud, meta)` — cache-hit / real-CSV / synthetic-fallback aware | T-02 |
| `load_and_preprocess_paysim()` | Core leakage-free transform: drop IDs/fraud flags → `log1p` (5 monetary cols) → one-hot `type` (drop-first) → `StandardScaler` → contiguous `float32` | T-02 |
| `generate_synthetic_paysim()` | 200k-row synthetic PaySim-shaped fallback so teammates can unit-test without the real CSV | T-02 (unblock strategy) |
| `build_stratified_shards()` | Checksummed stratified subsets (100k/500k/1M/3M/6.36M) with SHA-256 manifest | T-08 |
| `get_stratified_sample()` | Ad-hoc stratified 50k/10k-row samples (fraud-rate preserved) for quick tests | T-02 (hour breakdown item) |
| `profile_cluster_fraud_risk()` | Post-hoc cluster → `isFraud` risk-tier mapping (Low/Medium/High by fraud-lift tercile) | T-12 |
| `generate_pipeline_sanity_plots()` | Raw vs. `log1p`+`StandardScaler` distribution plot for report evidence | Analysis/plots (hour breakdown) |

### Execution outcome (run against the real dataset)
The 470.67 MB `PS_20174392719_1491204439457_log.csv` was copied from `Assignment1/` into `Assignment2/BITS_PAML_SMS_G8_A/data/` (gitignored, matching the existing `data/*.csv` rule) and the pipeline was run end-to-end:

- **Full preprocessing**: `6,362,620 × 10` rows processed in **6.74s**; output `X` = 254.50 MB `float32`, **zero NaNs**, fraud rate **0.1291%**.
- **Cache hit re-run**: same shape loaded from `.npy` cache in **0.06s** (vs. 6.74s cold) — confirms the caching path works as designed.
- **Artifacts written to `data/`**: `paysim_X_float32.npy` (254.50 MB), `paysim_isFraud_uint8.npy` (6.07 MB), `paysim_scaler_stats.npz`.
- **Artifacts written to `data/shards/`**: 5 checksummed stratified shard pairs (`paysim_X_{100k,500k,1M,3M,6.36M}.npy` + matching `_y_` labels) and `checksums.json` (SHA-256 + fraud rate per shard, all consistently ≈0.129%).
- **Sanity plot**: `results/figures/pipeline_sanity_checks.png` — visually confirms the raw right-skewed `amount` distribution becomes well-behaved after `log1p` + `StandardScaler`.
- **Cross-module integration check**: imported Member 1's `src/evaluation.load_benchmark_matrix()` after the run — it now auto-detects `mode='paysim_cached'` and loads the full `6,362,620 × 10` real matrix instead of its synthetic fallback. This unblocks T-09/T-10/T-11 for Members 1 and 3.

### Tests added & results
`tests/test_data_pipeline.py` (new `tests/` package) — 5 synthetic-data-only tests, **all passing**:
1. `test_synthetic_paysim_shape_and_dtype` — shape `(5000, 10)`, `float32`, C-contiguous, `y` is `int8`.
2. `test_synthetic_paysim_is_leakage_free_and_finite` — no NaNs/Infs; feature count matches `FEATURE_DIM`.
3. `test_get_stratified_sample_preserves_fraud_rate` — subsample fraud rate within 2% of full-population rate.
4. `test_get_stratified_sample_full_population_passthrough` — requesting the full row count returns an identical array.
5. `test_profile_cluster_fraud_risk_assigns_lift_and_tiers` — output CSV has correct row count, valid risk tiers, and is sorted by descending fraud-lift.

```
============================== 5 passed in 2.76s ==============================
```

### Other repo changes made alongside the module
- `.gitignore`: added `data/shards/` so generated shard binaries stay untracked (the existing `data/*.npy` rule only covered the top-level `data/` folder, not the nested shards directory).
- Removed temporary inspection scripts and `__pycache__`/`.pytest_cache` artifacts created during development.

### Still pending (blocked on teammates / later checkpoints — not independently completable)
- **End-to-end `Group8_A2_Notebook.ipynb` integration** (5.0h item) — needs Member 3's `parallel_kmeans.py` and Member 4's `baselines.py`, neither of which exists in `src/` yet.
- **Running `profile_cluster_fraud_risk()` on real cluster labels** — function is implemented and unit-tested, but needs actual `labels`/`centroids` output from Member 3's T-07/T-09 (Checkpoint 1 dry run / strong-scaling run).
- **Report Sections 1–2 drafting** and **final `.docx` compilation** (T-16, Gate 4) — writing/formatting work, not yet started.

---

## Task-by-task breakdown (Project Tracker, Dec 11–20, 2026)

| Task | Date | Deliverable | Depends on / Blocks | Status |
|---|---|---|---|---|
| **T-01** (shared, all members) | Dec 11 | Finalize repo layout, CLI/config flags, shared_memory float32 contract, seed standards | Root task — blocks T-02 | Already in place (`config.py`) |
| **T-02** | Dec 11 | Build leakage-free PaySim loader → `data_pipeline.py` | Depends T-01; blocks T-06, T-08, T-09, T-11 (critical "Data Gate") | ✅ Done |
| **T-07** (shared, all members) | Dec 14 | Checkpoint 1: end-to-end dry run on a 500k stratified slice across P=1,2,4 | Depends T-04/05/06 | ⏳ Pending (needs Members 3/4 modules) |
| **T-08** | Dec 14 | Generate & checksum full 6.36M float32 `.npy` shards + stratified subsets (100k/500k/1M/3M/6.36M) | Depends T-02, T-07; blocks T-09/10/11/12 (critical "Full Data" gate) | ✅ Done |
| **T-12** | Dec 16 | Post-hoc cluster risk profiling → `results/cluster_profiles.csv` | Depends T-07, T-08; blocks T-16, T-18 | 🟡 Function implemented & tested; real run blocked on Member 3's labels |
| **T-13** (shared, all members) | Dec 17 | Checkpoint 2: freeze all result CSVs/plots | — | ⏳ Pending |
| **T-16** | Dec 18 | Draft Report **Sections 1–2** | Depends T-12, T-13 | ⏳ Not started |
| **T-19** (shared, all members) | Dec 19 | Checkpoint 3: peer cross-review | — | ⏳ Pending |
| **T-20** (shared, all members) | Dec 20 | Final submission packaging | Depends T-19 | ⏳ Pending |

---

## Hour allocation (23.0h total)

**Code & experiments (13.0h):**
- `data_pipeline.py` — schema checks, `log1p`, one-hot encoding, `StandardScaler` (4.5h) — ✅ done
- float32 `.npy` cache + stratified 50k/10k splits (3.5h) — ✅ done
- End-to-end `Group8_A2_Notebook.ipynb` integration across all 4 members' modules (5.0h) — ⏳ pending (blocked)

**Analysis, plots & report (8.0h):**
- Feature distribution & post-transform sanity-check plots (2.5h) — ✅ done
- Report **Sec 1** (Dataset & Leakage-Free Pipeline) + **master `.docx` formatting** and AI/source declarations for the whole report (5.5h) — ⏳ not started

**Team syncs (2.0h):** Kickoff, Sync 1, Sync 2, Final Review (0.5h each) — ⏳ ongoing per schedule

---

## Leadership/coordination duties (beyond her own module)
- **Leads Gate 1 (Dec 11, Kickoff & Schema Lock):** locking the float32 (6.36M×10) array contract, shared_memory naming, repo structure for the whole team. *(Contract is now concretely backed by a working `data_pipeline.py` that produces exactly this array.)*
- **Compiles Gate 4 (Dec 20, Final Submission Audit):** verifying clean top-to-bottom notebook execution and that all plots/tables are correctly placed in `Group8_A2.docx` before submission.
- Owns **final `.docx` compilation** of the whole report (merging all 4 members' sections) in addition to writing her own Sec 1–2.

---

## Next steps
1. Hand off/coordinate with Member 3 to build `src/parallel_kmeans.py` and Member 4 to build `src/baselines.py`, consuming `load_paysim_prepared()` and the stratified shards already available in `data/shards/`.
2. Once real cluster labels exist, run `profile_cluster_fraud_risk()` against them and commit `results/tables/cluster_profiles.csv`.
3. Integrate all four modules into `notebooks/Group8_A2_Starter.ipynb` end-to-end.
4. Draft Report Sections 1–2 and begin assembling the final `Group8_A2.docx`.
