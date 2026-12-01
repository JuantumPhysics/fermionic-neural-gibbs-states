#!/usr/bin/env python3
"""Plot Fig. 2E from the clean Fig. 2D structure-factor grid.

The default normalization includes a factor of four;
--normalization unscaled omits it.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

import csv

from plot_fig2d import DATA, read_data


def path_points():
    indices = [(x, 0) for x in range(5)]
    indices += [(4, y) for y in range(1, 5)]
    indices += [(n, n) for n in range(3, -1, -1)]
    q = np.asarray(indices) * (2*np.pi/8)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return indices, distance


def derive(path, normalization):
    indices, x = path_points()
    output = []
    for beta, coordinates, values in read_data(path, normalization):
        grid = {tuple(k): value for k, value in zip(coordinates, values)}
        for (ix, iy), distance in zip(indices, x):
            output.append((beta, int(ix), int(iy), float(distance), float(grid[(ix, iy)])))
    return output


def export_data_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='new CSV file')
    p.add_argument('--input', type=Path, default=DATA)
    p.add_argument('--normalization', choices=('factor4', 'unscaled'), default='factor4')
    a = p.parse_args()
    if a.input.resolve() == a.output.resolve():
        p.error('output must differ from input')
    rows = derive(a.input, a.normalization)
    with a.output.open('x', newline='') as f:
        writer = csv.writer(f); writer.writerow(['beta', 'qx_index', 'qy_index', 'distance', 'structure_factor']); writer.writerows(rows)
    print(f'Wrote {len(rows)} path values to {a.output}')



from plot_fig2d import BETAS


def plot(data, output, normalization):
    rows = derive(data, normalization)
    norm = Normalize(vmin=min(BETAS), vmax=max(BETAS))
    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    for beta in BETAS:
        group = [r for r in rows if np.isclose(r[0], beta, atol=1e-10, rtol=0)]
        ax.plot([r[3] for r in group], [r[4] for r in group], marker='o', markersize=3, color=cmap(norm(beta)))
    _, distance = path_points()
    ax.set_xticks([distance[0], distance[4], distance[8], distance[-1]], [r'$\Gamma$', '$X$', '$M$', r'$\Gamma$'])
    ax.set_ylabel(r'$S(\mathbf{q})$')
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax)
    colorbar.set_label(r'$\beta$')
    fig.savefig(output); plt.close(fig)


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
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
