#!/usr/bin/env python3
"""Plot the Fig. 2D spin-structure-factor maps from bundled clean data.

The default normalization includes a factor of four; the optional
'unscaled' normalization omits it. See data/fig2d/README.md.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data' / 'fig2d' / 'structure_factor.csv'
BETAS = (.5, 1., 2., 3.)


def read_data(path, normalization):
    if normalization not in ('factor4', 'unscaled'):
        raise ValueError('normalization must be factor4 or unscaled')
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 256:
        raise ValueError('expected 256 momentum values')
    values = []
    scale = 1. if normalization == 'factor4' else .25
    for beta in BETAS:
        group = [r for r in rows if np.isclose(float(r['beta']), beta, atol=1e-10, rtol=0)]
        keys = {(int(r['qx_index']), int(r['qy_index'])) for r in group}
        if len(group) != 64 or keys != {(x,y) for x in range(8) for y in range(8)}:
            raise ValueError(f'invalid momentum grid for beta={beta}')
        values.append((beta, np.array([(int(r['qx_index']), int(r['qy_index'])) for r in group]),
                       scale * np.array([float(r['historical_structure_factor']) for r in group])))
    return values


def plot(data, output, normalization):
    results = read_data(data, normalization)
    vals = np.concatenate([v for _, _, v in results])
    if not np.all(np.isfinite(vals)):
        raise ValueError('structure factor must be finite')
    fig, axes = plt.subplots(ncols=4, figsize=(9.0, 2.4), sharex=True, sharey=True)
    ticks = [0, np.pi/2, np.pi, 3*np.pi/2]
    ticklabels = ['$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$']
    qeps = np.pi/8
    for ax, (beta, indices, v) in zip(axes, results):
        momentum = indices * (2 * np.pi / 8)
        im = ax.scatter(momentum[:,0], momentum[:,1], c=v, cmap='viridis', vmin=vals.min(), vmax=vals.max())
        ax.set(aspect='equal', xlim=(-qeps, 2*np.pi-qeps), ylim=(-qeps, 2*np.pi-qeps),
               title=fr'$\beta={beta:.1f}$')
        ax.set_xticks(ticks, ticklabels); ax.set_yticks(ticks, ticklabels)
    fig.subplots_adjust(wspace=.05, right=.9)
    cbar = fig.colorbar(im, ax=axes, orientation='vertical', fraction=.05, pad=.02)
    cbar.ax.set_title(r'$S(\mathbf{q})$')
    fig.savefig(output, bbox_inches='tight'); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--input', type=Path, default=DATA)
    p.add_argument('--normalization', choices=('factor4', 'unscaled'), default='factor4')
    a = p.parse_args()
    if a.output.exists() or a.output.resolve() == a.input.resolve():
        p.error('choose a new output path different from input')
    plot(a.input, a.output, a.normalization)


if __name__ == '__main__':
    main()
