#!/usr/bin/env python3
"""Plot Fig. 1B from the packaged numerical data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data' / 'fig1b'


if __package__:
    from .plotting import read_csv
else:
    from plotting import read_csv


def plot(folder, output, shift_infinity=False):
    meta = json.loads((folder / 'metadata.json').read_text())
    E0 = meta['ground_state_energy']
    exact, tpq, nqs = (read_csv(folder / f'{name}.csv') for name in ('exact', 'tpq', 'nqs'))
    fig, ax = plt.subplots(figsize=(4.0, 3.2), constrained_layout=True)
    b = np.array([float(r['beta']) for r in tpq])
    E = np.array([float(r['energy']) for r in tpq]) - E0
    spread = np.array([float(r['weighted_sample_spread']) for r in tpq])
    ax.fill_between(b, E - spread, E + spread, color='red', alpha=.3, label=r'TPQ $1\sigma$')
    for stage in ('work', 'cooling'):
        rows = [r for r in nqs if r['stage'] == stage]
        if not rows:
            raise ValueError(f'No {stage} measurements')
        ax.errorbar([float(r['beta']) for r in rows],
                    [float(r['energy']) - E0 for r in rows],
                    yerr=[float(r['sigma']) for r in rows],
                    linestyle='none', fmt='o', markersize=1,
                    alpha=.5 if stage == 'work' else 1,
                    color='grey' if stage == 'work' else plt.get_cmap('tab20').colors[0],
                    label=r'$V_0=0$' if stage == 'cooling' else None)
    ax.plot([float(r['beta']) for r in exact],
            [float(r['energy']) - E0 for r in exact], color='red', label='Exact', zorder=100)
    # Select the requested energy reference.
    infinity = meta['consistently_shifted_e_infinity'] if shift_infinity else meta['historical_e_infinity_line']
    label = r'$E_\infty-E_0$' if shift_infinity else r'$E_\infty$'
    ax.axhline(infinity, color='orange', linestyle='--', label=label)
    ax.axhline(meta['first_excited_energy_float32'] - E0, color='green', linestyle='--', label=r'$E_1$')
    ax.set(xlim=(0, 2), ylim=meta['historical_autoscaled_ylim'], yscale='log',
           xlabel=r'$\beta$', ylabel=r'$\langle \hat H\rangle_\beta-E_0$')
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(x) for x in (r'TPQ $1\sigma$', 'Exact', label, r'$E_1$', r'$V_0=0$')]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], title=r'$V=6.5$', frameon=False)
    ax.text(.03, .04, 'B', transform=ax.transAxes, fontsize=13)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--shift-infinity', action='store_true',
                        help='plot the E_infinity - E0 reference line')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose another path')
    plot(args.data_dir, args.output, shift_infinity=args.shift_infinity)


if __name__ == '__main__':
    main()
