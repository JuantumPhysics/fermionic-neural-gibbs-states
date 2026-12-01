#!/usr/bin/env python3
"""Plot Fig. 2B from the bundled connected spin correlations."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data' / 'fig2b'
BETAS = (.5, 1., 2., 3.)


def plot(folder, output):
    with (folder / 'correlations.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    # Same colors and linear alpha ramp used in notebook's signed-bubble plot.
    cdict = {'red': ((0.,1.,1.),(.5,1.,1.),(1.,0.,0.)),
             'green': ((0.,0.,0.),(.5,1.,1.),(1.,0.,0.)),
             'blue': ((0.,0.,0.),(.5,1.,1.),(1.,1.,1.))}
    colors = LinearSegmentedColormap('IntenseRdBu', cdict)(np.linspace(0, 1, 512))
    colors[:, 3] = 2 * np.abs(np.linspace(0, 1, 512) - .5)
    cmap = ListedColormap(colors)
    vmax = max(abs(float(r['connected_correlation'])) for r in rows)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0., vmax=vmax)
    fig, axes = plt.subplots(ncols=4, figsize=(9.0, 2.4), sharex=True, sharey=True)
    for ax, beta in zip(axes, BETAS):
        group = [r for r in rows if np.isclose(float(r['beta']), beta, atol=1e-10, rtol=0)]
        if len(group) != 80:
            raise ValueError(f'Expected 80 displacement values for beta={beta}, got {len(group)}')
        x = [int(r['dx']) for r in group]; y = [int(r['dy']) for r in group]
        c = np.array([float(r['connected_correlation']) for r in group])
        image = ax.scatter(x, y, c=c, s=100, cmap=cmap, norm=norm, linewidths=0, edgecolors='none')
        for xi, yi, val in zip(x, y, c):
            ax.text(xi, yi, '+' if val >= 0 else '−', ha='center', va='center', fontsize=8, clip_on=True)
        ax.set(aspect='equal', title=fr'$\beta={beta:.1f}$')
        ax.set_xticks(range(-4, 5, 2)); ax.set_yticks(range(-4, 5, 2))
        ax.margins(.1)
    fig.subplots_adjust(wspace=.05, right=.9)
    cbar = fig.colorbar(image, ax=axes, orientation='vertical', fraction=.05, pad=.02)
    cbar.ax.set_title(r'$C_{ss}(\mathbf{d})$')
    fig.savefig(output, bbox_inches='tight')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--data-dir', type=Path, default=DATA)
    a = p.parse_args()
    if a.output.exists():
        p.error('output already exists; choose another path')
    plot(a.data_dir, a.output)


if __name__ == '__main__':
    main()
