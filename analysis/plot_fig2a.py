#!/usr/bin/env python3
"""Plot Fig. 2A from packaged NQS and dQMC plotting values."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parents[1] / 'data' / 'fig2a'
CURVES = ((2., 26), (2., 28), (4., 26), (6.5, 26))


if __package__:
    from .plotting import read_csv
else:
    from plotting import read_csv


def plot(folder, output):
    metadata = json.loads((folder / 'metadata.json').read_text())
    nqs, qmc = (read_csv(folder / f'{name}.csv') for name in ('nqs', 'dqmc'))
    fig, ax = plt.subplots(figsize=(4.0, 3.2), constrained_layout=True)
    for i, (u, n) in enumerate(CURVES):
        reference = [r for r in qmc if float(r['U']) == u and int(r['n_per_spin']) == n]
        if not reference:
            raise ValueError(f'No dQMC reference for U={u}, n_per_spin={n}')
        ax.plot([float(r['beta']) for r in reference], [float(r['energy']) for r in reference],
                color='grey', zorder=0, label='dQMC' if i == 0 else None)
        for stage in ('work', 'cooling'):
            rows = [r for r in nqs if float(r['U']) == u and int(r['n_per_spin']) == n and r['stage'] == stage]
            if not rows:
                raise ValueError(f'No {stage} NQS series for U={u}, n_per_spin={n}')
            doping = 100 * (1 - 2*n/64)
            label = fr'$U={u:.1f},\ \delta={doping:.1f}\%$' if stage == 'cooling' else None
            ax.errorbar([float(r['beta']) for r in rows], [float(r['energy']) for r in rows],
                        yerr=[float(r['sigma']) for r in rows], linestyle='none', fmt='.',
                        markersize=6 if stage == 'work' else 1,
                        color='grey' if stage == 'work' else plt.get_cmap('tab20').colors[i],
                        alpha=.5 if stage == 'work' else 1, label=label)
    ax.set(xlim=(0, 3), ylim=metadata['historical_autoscaled_ylim'],
           xlabel=r'$\beta$', ylabel=r'$\langle\hat H\rangle_\beta$')
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index('dQMC')] + [i for i, label in enumerate(labels) if label != 'dQMC']
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=7)
    ax.text(.03, .90, 'A', transform=ax.transAxes, fontsize=13)
    fig.savefig(output)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--data-dir', type=Path, default=DATA)
    a = p.parse_args()
    if a.output.exists():
        p.error('output already exists; choose a new path')
    plot(a.data_dir, a.output)


if __name__ == '__main__':
    main()
