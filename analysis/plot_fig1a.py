#!/usr/bin/env python3
"""Plot manuscript Fig. 1A from the small, standardized release data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data' / 'fig1a'


def read_data(folder):
    meta = json.loads((folder / 'metadata.json').read_text())
    with (folder / 'exact.csv').open(newline='') as f:
        exact = list(csv.DictReader(f))
    with (folder / 'nqs.csv').open(newline='') as f:
        runs = list(csv.DictReader(f))
    return meta, exact, runs


def plot(folder, output):
    meta, exact, rows = read_data(folder)
    e0 = meta['ground_state_energy']
    fig, ax = plt.subplots(figsize=(4.0, 3.2), constrained_layout=True)
    markers = ('o', 'x', 'v')
    colors = plt.get_cmap('tab20').colors
    for i, beta0 in enumerate((.25, .5, 1.)):
        for stage in ('work', 'cooling'):
            subset = [r for r in rows if float(r['beta0']) == beta0 and r['stage'] == stage]
            if not subset:
                raise ValueError(f'No {stage} rows for beta0={beta0}')
            x = np.array([float(r['beta']) for r in subset])
            y = np.array([float(r['energy']) - e0 for r in subset])
            err = np.array([float(r['sigma']) for r in subset])
            ax.errorbar(x, y, yerr=err, linestyle='none', fmt=markers[i], markersize=2,
                        alpha=.5 if stage == 'work' else 1.,
                        color='grey' if stage == 'work' else colors[i],
                        label=fr'$\beta_0={beta0:.2f}$' if stage == 'cooling' else None)
    ax.plot([float(r['beta']) for r in exact], [float(r['energy']) - e0 for r in exact],
            label='Exact', zorder=100, color='red')
    ax.set(xlim=(0, 2), ylim=(.3, None), xlabel=r'$\beta$',
           ylabel=r'$\langle \hat H\rangle_\beta-E_0$', yscale='log')
    ax.annotate('building correlations', xy=(.37, 2.3), xytext=(.08, 1.8),
                fontsize=6, arrowprops={'arrowstyle': '-|>', 'color': 'black'})
    ax.annotate('correlated thermal states', xy=(1.30, .95), xytext=(.65, .73),
                fontsize=6, arrowprops={'arrowstyle': '-|>', 'color': 'black'})
    ax.text(.03, .04, 'A', transform=ax.transAxes, fontsize=13)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index('Exact')] + [labels.index(fr'$\beta_0={b:.2f}$') for b in (.25, .5, 1.)]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new PDF, PNG or other Matplotlib-supported file')
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new output path')
    if args.output.resolve() in {(args.data_dir / name).resolve() for name in ('metadata.json', 'exact.csv', 'nqs.csv')}:
        parser.error('output must not overwrite input data')
    plot(args.data_dir, args.output)


if __name__ == '__main__':
    main()
