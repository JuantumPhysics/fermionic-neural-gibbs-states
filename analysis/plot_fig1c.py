#!/usr/bin/env python3
"""Plot manuscript Fig. 1C using only clean, bundled release data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parents[1] / 'data' / 'fig1c'


if __package__:
    from .plotting import read_csv
else:
    from plotting import read_csv


def plot(folder, output):
    metadata = json.loads((folder / 'metadata.json').read_text())
    nqs, tpq, ground = (read_csv(folder / f'{name}.csv') for name in ('nqs', 'tpq', 'ground_state'))
    fig, ax = plt.subplots(figsize=(4.0, 3.2), constrained_layout=True)
    for i, u in enumerate((1, 2, 4)):
        for stage in ('work', 'cooling'):
            rows = [r for r in nqs if int(r['U']) == u and r['stage'] == stage]
            if not rows:
                raise ValueError(f'No {stage} measurements for U={u}')
            ax.errorbar([float(r['beta']) for r in rows], [float(r['energy']) for r in rows],
                        yerr=[float(r['sigma']) for r in rows], linestyle='none', fmt='.',
                        markersize=1 if stage == 'cooling' else 6,
                        color='grey' if stage == 'work' else plt.get_cmap('tab20').colors[i],
                        alpha=.5 if stage == 'work' else 1)
        points = [r for r in tpq if int(r['U']) == u]
        if not points:
            raise ValueError(f'No TPQ reference for U={u}')
        ax.plot([float(r['beta']) for r in points], [float(r['energy']) for r in points],
                color='red', zorder=1, label='TPQ' if i == 0 else None)
        matches = [r for r in ground if int(r['U']) == u]
        if len(matches) != 1:
            raise ValueError(f'Expected one ground-state reference for U={u}')
        E0 = float(matches[0]['energy'])
        ax.axhline(E0, color='black', linestyle='--')
        ax.text(.1, E0 + .5, fr'$U={u}$', zorder=1)
    ax.set(xlim=(0, 4), ylim=metadata['historical_autoscaled_ylim'],
           xlabel=r'$\beta$', ylabel=r'$\langle \hat H\rangle_\beta$')
    ax.text(.94, .31, 'C', transform=ax.transAxes, fontsize=13, ha='right')
    ax.legend(frameon=False)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose another path')
    plot(args.data_dir, args.output)


if __name__ == '__main__':
    main()
