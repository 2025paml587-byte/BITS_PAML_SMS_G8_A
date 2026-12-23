"""Role D: reproducible EXP-05 and A1 cost-model checks."""
from itertools import product

import numpy as np
import pandas as pd

from config import CONVERGENCE_TOL, DTYPE, KMEANS_PARALLEL_ROUNDS, MAX_LLOYD_ITERS
from src.parallel_kmeans import ParallelKMeans

SEEDS = (42, 100, 2026)


def engine_payload(k, d, p):
    """Lloyd numeric payload as counted by the frozen A2 engine.

    Centroids and partial sums are float64, counts int64, and each worker
    returns a float64 inertia. Python serialization overhead is excluded.
    """
    return p * (2 * k * d * 8 + k * 8 + 8)


def run_crossover(X, seeds=SEEDS, checkpoint=None):
    records = []
    if checkpoint is not None and checkpoint.exists():
        records = pd.read_csv(checkpoint).to_dict('records')
    completed = {(r['d_features'], r['k_clusters'], r['seed'], r['n_workers']) for r in records}
    for d, k, seed, p in product((6, 10), (2, 5, 8, 12), seeds, (1, 4)):
        if (d, k, seed, p) in completed:
            continue
        subset = np.ascontiguousarray(X[:, :d], dtype=DTYPE)
        print(f'EXP-05 d={d} k={k} seed={seed} P={p}', flush=True)
        result = ParallelKMeans(
            n_clusters=k, n_workers=p, init_method='kmeans||',
            oversample_factor=2*k, init_rounds=KMEANS_PARALLEL_ROUNDS,
            max_iter=MAX_LLOYD_ITERS, tol=CONVERGENCE_TOL,
            random_state=seed, compute_labels=False, chunk_rows=25_000,
        ).fit(subset)
        records.append(dict(n_rows=len(subset), d_features=d, k_clusters=k,
                            seed=seed, n_workers=p, iterations=result.n_iter,
                            total_time_s=result.total_time_s, init_s=result.init_time_s,
                            lloyd_s=result.lloyd_time_s, inertia=result.inertia,
                            ipc_bytes_per_iter=result.comm_bytes_lloyd / result.n_iter,
                            predicted_ipc_bytes=engine_payload(k, d, p)))
        if checkpoint is not None:
            pd.DataFrame(records).to_csv(checkpoint, index=False)
    df = pd.DataFrame(records)
    baseline = df[df.n_workers == 1].set_index(['d_features', 'k_clusters', 'seed'])
    df['speedup'] = [baseline.loc[(r.d_features, r.k_clusters, r.seed), 'total_time_s'] / r.total_time_s
                     for r in df.itertuples()]
    df['efficiency'] = df.speedup / df.n_workers
    df['work_per_worker'] = df.n_rows * df.k_clusters * df.d_features / df.n_workers
    df['lloyd_s_per_iter'] = df.lloyd_s / df.iterations
    df['a1_compute_s_per_iter'] = 1e-9 * df.work_per_worker
    df['a1_payload_bytes'] = 8 * df.n_workers * df.k_clusters * (2 * df.d_features + 1)
    df['a1_comm_s_per_iter'] = 2e-3 + 1e-9 * df.a1_payload_bytes
    df['a1_total_s_per_iter'] = df.a1_compute_s_per_iter + df.a1_comm_s_per_iter
    df['lloyd_time_ratio'] = df.lloyd_s_per_iter / df.a1_total_s_per_iter
    return df


def summarize_crossover(df):
    metrics = ['total_time_s', 'init_s', 'lloyd_s_per_iter', 'iterations', 'inertia', 'speedup', 'efficiency',
               'a1_compute_s_per_iter', 'a1_comm_s_per_iter', 'a1_total_s_per_iter', 'lloyd_time_ratio',
               'ipc_bytes_per_iter', 'predicted_ipc_bytes']
    summary = df.groupby(['n_rows', 'd_features', 'k_clusters', 'n_workers'])[metrics].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    return summary.reset_index()


def audit_strong_scaling(df):
    """Compare measured run times to ideal compute scaling and Amdahl fit."""
    df = df[df.record_type == 'seed_run'].copy()
    baseline = df[df.n_workers == 1].set_index('seed')
    df['ideal_total_s'] = [baseline.loc[r.seed, 'total_time_s'] / r.n_workers for r in df.itertuples()]
    df['work_per_worker'] = df.n_rows * df.k_clusters * df.d_features / df.n_workers
    df['engine_payload_bytes'] = [engine_payload(r.k_clusters, r.d_features, r.n_workers) for r in df.itertuples()]
    df['a1_payload_bytes'] = 8 * df.n_workers * df.k_clusters * (2 * df.d_features + 1)
    df['a1_compute_s_per_iter'] = 1e-9 * df.work_per_worker
    df['a1_comm_s_per_iter'] = 2e-3 + 1e-9 * df.a1_payload_bytes
    df['a1_total_s_per_iter'] = df.a1_compute_s_per_iter + df.a1_comm_s_per_iter
    df['payload_difference_bytes'] = df.engine_payload_bytes - df.ipc_bytes_per_iter
    df['barrier_s_per_iter'] = df.barrier_wait_s / df.iterations
    # The Role B stage split can be proportional estimates; this fit is a
    # descriptive proxy, not an independent measurement of IPC latency.
    design = np.column_stack([np.ones(len(df)), df.engine_payload_bytes])
    alpha, inv_beta = np.linalg.lstsq(design, df.barrier_s_per_iter, rcond=None)[0]
    df['alpha_s_fit'] = alpha
    df['inverse_beta_s_per_byte_fit'] = inv_beta
    df['predicted_barrier_s_per_iter'] = design @ np.array([alpha, inv_beta])
    df['barrier_residual_s_per_iter'] = df.barrier_s_per_iter - df.predicted_barrier_s_per_iter
    df['speedup'] = [baseline.loc[r.seed, 'total_time_s'] / r.total_time_s for r in df.itertuples()]
    nonbase = df.n_workers > 1
    df.loc[nonbase, 'amdahl_serial_fraction'] = ((1 / df.loc[nonbase, 'speedup']) - (1 / df.loc[nonbase, 'n_workers'])) / (1 - 1 / df.loc[nonbase, 'n_workers'])
    return df


def h3_verdict(df):
    means = df[(df.d_features == 10) & (df.n_workers == 4)].groupby('k_clusters').speedup.mean()
    high, low = means.loc[8], means.loc[2]
    passed = [high >= 3.0, low < 2.3]
    return dict(hypothesis='H3', verdict=('Supported' if all(passed) else 'Partial' if any(passed) else 'Refuted'),
                evidence=f'k=8 mean speedup {high:.3f}x; k=2 mean speedup {low:.3f}x')
