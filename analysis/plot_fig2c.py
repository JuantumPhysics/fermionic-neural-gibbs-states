#!/usr/bin/env python3
"""Plot Fig. 2C from the clean Fig. 2B correlation data."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

import csv


DATA = Path(__file__).resolve().parents[1] / 'data' / 'fig2b' / 'correlations.csv'
BETAS = (.5, 1., 2., 3.)


def derive(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    output = []
    expected = {(x,y) for x in range(-4,5) for y in range(-4,5)} - {(0,0)}
    if len(rows) != 320:
        raise ValueError('Expected exactly 320 Fig. 2B correlation entries')
    for beta in BETAS:
        group = [r for r in rows if np.isclose(float(r['beta']), beta, atol=1e-10, rtol=0)]
        if len(group) != 80 or len({float(r['beta']) for r in group}) != 1:
            raise ValueError(f'Unexpected beta grouping for {beta}')
        ds = np.array([(int(r['dx']), int(r['dy'])) for r in group], dtype=int)
        if {tuple(d) for d in ds} != expected:
            raise ValueError(f'Incomplete or duplicated displacement grid at beta {beta}')
        values = np.array([float(r['connected_correlation']) for r in group])
        if not np.all(np.isfinite(values)):
            raise ValueError('Non-finite connected correlation')
        # For L=8 each signed component at ±4 occurs for four ordered
        # site pairs; every other signed component occurs for eight. Their
        # product is the number of ordered site pairs for this displacement.
        multiplicities = np.prod(np.where(np.abs(ds) == 4, 4, 8), axis=1)
        radii = np.linalg.norm(ds, axis=1).astype(np.float32)
        for radius in np.unique(radii):
            mask = radii == radius
            mean = np.average(values[mask], weights=multiplicities[mask])
            output.append((float(group[0]['beta']), float(radius), float(mean)))
    return output


def export_data_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new CSV file; must not exist')
    parser.add_argument('--input', type=Path, default=DATA)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('output must differ from input')
    result = derive(args.input)
    with args.output.open('x', newline='') as f:
        w = csv.writer(f); w.writerow(['beta', 'radius', 'connected_correlation']); w.writerows(result)
    print(f'Wrote {len(result)} radial values to {args.output}')





def plot(input_data, output):
    rows = derive(input_data)
    betas = [r[0] for r in rows]
    norm = Normalize(vmin=min(betas), vmax=max(betas))
    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    for beta in BETAS:
        values = [r for r in rows if np.isclose(r[0], beta, atol=1e-10, rtol=0)]
        ax.plot([r[1] for r in values], [r[2] for r in values], color=cmap(norm(values[0][0])))
    ax.axhline(0, color='black')
    ax.set(xlabel=r'$|\mathbf{d}|$', ylabel=r'$C_{ss}(|\mathbf{d}|)$',
           xlim=(1, max(r[1] for r in rows)))
    ax.set_xticks(np.arange(1, int(np.ceil(max(r[1] for r in rows))) + 1))
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax)
    colorbar.set_label(r'$\beta$')
    fig.savefig(output)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--input', type=Path, default=DATA)
    a = p.parse_args()
    if a.output.exists() or a.output.resolve() == a.input.resolve():
        p.error('choose a new output path different from input')
    plot(a.input, a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
