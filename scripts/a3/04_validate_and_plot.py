"""Run Role D cost audit, crossover sweep and publication figures."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import A3_TABLES_DIR, A3_FIGURES_DIR, PROCESSED_X_NPY, EXPECTED_ROWS, FEATURE_DIM, DTYPE
from src.a3.cost_model_validator import run_crossover, summarize_crossover, audit_strong_scaling, h3_verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true', help='Use existing PaySim results without running EXP-05.')
    parser.add_argument('--synthetic-rows', type=int, help='Smoke test only; do not overwrite PaySim outputs.')
    args = parser.parse_args()
    tables = A3_TABLES_DIR
    figures = A3_FIGURES_DIR
    if args.synthetic_rows:
        tables = tables / 'smoke'
        figures = figures / 'smoke'
        tables.mkdir(exist_ok=True)
        figures.mkdir(exist_ok=True)
    strong = pd.read_csv(A3_TABLES_DIR / 'a3_exp02_strong_scaling.csv')
    weak = pd.read_csv(A3_TABLES_DIR / 'a3_exp03_weak_scaling.csv')
    audit = audit_strong_scaling(strong)
    audit.to_csv(tables / 'a3_cost_audit.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, df, metric, label in [(axes[0], strong, 'speedup_s_p', 'Strong speedup (×)'), (axes[1], weak, 'weak_efficiency_pct', 'Weak efficiency (%)')]:
        stats = df[df.record_type == 'seed_run'].groupby('n_workers')[metric].agg(['mean', 'std'])
        ax.errorbar(stats.index, stats['mean'], yerr=stats['std'], marker='o', capsize=4)
        ax.set(xlabel='Workers', ylabel=label, xticks=stats.index)
        ax.grid(alpha=.25)
    fig.savefig(figures / 'a3_scaling.png', dpi=300)
    plt.close(fig)
    path = tables / 'a3_exp05_crossover.csv'
    if not args.audit_only:
        if args.synthetic_rows:
            X = np.random.default_rng(42).normal(size=(args.synthetic_rows, FEATURE_DIM)).astype(DTYPE)
        else:
            X = np.load(PROCESSED_X_NPY, mmap_mode='r')
            if X.shape != (EXPECTED_ROWS, FEATURE_DIM) or X.dtype != DTYPE:
                raise ValueError('PaySim cache does not match locked schema')
        checkpoint = tables / 'a3_exp05_checkpoint.csv'
        run_crossover(X, checkpoint=checkpoint).to_csv(path, index=False)
        checkpoint.unlink(missing_ok=True)
    fraud = pd.read_csv(A3_TABLES_DIR / 'a3_fraud_enrichment.csv')
    runs = fraud[fraud.record_type == 'seed_run']
    paired = runs.pivot(index='seed', columns='variant', values=['fit_time_s', 'final_wcss', 'iterations'])
    full = 'Distributed K-Means|| (P=4)'
    seq = 'Sequential k-means++ (P=1)'
    mini = 'Mini-Batch K-Means (b=20k)'
    inertia_gap = (100 * (paired['final_wcss'][full] / paired['final_wcss'][seq] - 1)).mean()
    time_reduction = (100 * (1 - paired['fit_time_s'][mini] / paired['fit_time_s'][full])).mean()
    mini_gap = (100 * (paired['final_wcss'][mini] / paired['final_wcss'][full] - 1)).mean()
    verdicts = [dict(hypothesis='H1', verdict='Pending', evidence=f'Role A paired mean WCSS change {inertia_gap:.2f}%; random-init iteration counts missing; requires Role C.'),
                dict(hypothesis='H2', verdict='Partial', evidence=f'Role A sklearn mini-batch proxy: mean time reduction {time_reduction:.2f}%, WCSS change {mini_gap:.2f}%; distributed P=4 mini-batch evidence pending.')]
    if path.exists():
        df = pd.read_csv(path)
        summary = summarize_crossover(df)
        summary.to_csv(tables / 'a3_exp05_summary.csv', index=False)
        fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
        for d, sub in summary[summary.n_workers == 4].groupby('d_features'):
            ax.errorbar(sub.k_clusters, sub.speedup_mean, yerr=sub.speedup_std, marker='o', capsize=4, label=f'd={d}')
        ax.axhline(1, color='gray', linestyle='--')
        ax.set(xlabel='Clusters k', ylabel='P=4 speedup (×)', xticks=[2, 5, 8, 12])
        ax.legend()
        ax.grid(alpha=.25)
        fig.savefig(figures / 'a3_crossover.png', dpi=300)
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
        for (d, p), sub in summary.groupby(['d_features', 'n_workers']):
            label = f'd={d}, P={p}'
            axes[0].errorbar(sub.a1_total_s_per_iter_mean, sub.lloyd_s_per_iter_mean,
                             yerr=sub.lloyd_s_per_iter_std, marker='o', label=label, capsize=3)
            axes[1].plot(sub.k_clusters, sub.ipc_bytes_per_iter_mean, marker='o', label=label)
        max_time = max(summary.a1_total_s_per_iter_mean.max(), summary.lloyd_s_per_iter_mean.max())
        axes[0].plot([0, max_time], [0, max_time], linestyle='--', color='gray', label='Equality')
        axes[0].set(xlabel='A1 modeled Lloyd time (s/iteration)', ylabel='Measured Lloyd time (s/iteration)')
        axes[1].set(xlabel='Clusters k', ylabel='Engine numeric IPC bytes / iteration', xticks=[2, 5, 8, 12])
        for ax in axes:
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        fig.savefig(figures / 'a3_cost_model.png', dpi=300)
        plt.close(fig)
        verdicts.append(h3_verdict(df) if not args.synthetic_rows else dict(hypothesis='H3', verdict='Pending', evidence='Synthetic smoke test only'))
    else:
        verdicts.append(dict(hypothesis='H3', verdict='Pending', evidence='Requires PaySim EXP-05'))
    pd.DataFrame(verdicts).to_csv(tables / 'a3_hypothesis_verdicts.csv', index=False)


if __name__ == '__main__':
    main()
