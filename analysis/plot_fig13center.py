#!/usr/bin/env python3
"""Plot Fig. 13 center: difference in total energy per lattice site."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

from plot_fig13left import ROOT, derive as derive_left


def derive(fig1c, supplement):
    return [(u, beta, en, et, (en-et)/16) for u, beta, en, sn, et, st, z in derive_left(fig1c, supplement)]


def export_data_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='new CSV file')
    p.add_argument('--fig1c-data', type=Path, default=ROOT / 'fig1c')
    p.add_argument('--supplement', type=Path, default=ROOT / 'fig13left')
    a = p.parse_args()
    rows = derive(a.fig1c_data, a.supplement)
    with a.output.open('x', newline='') as f:
        w = csv.writer(f); w.writerow(['U', 'beta', 'energy_nqs', 'energy_tpq', 'difference_per_site']); w.writerows(rows)
    print(f'Wrote {len(rows)} energy differences to {a.output}')





def plot(fig1c, supplement, output):
    rows = derive(fig1c, supplement)
    fig, ax = plt.subplots(figsize=(4,3), constrained_layout=True)
    ax.axhline(0, color='black')
    colors = plt.get_cmap('tab20').colors
    for i,u in enumerate((4,2,1)):
        group = [r for r in rows if r[0] == u]
        ax.scatter([r[1] for r in group], [r[4] for r in group], s=1, color=colors[i], label=fr'$U={u}$')
    ax.set(xlim=(0,4), ylim=(-.027920901487530982,.02325198098258421),
           xlabel=r'$\beta$', ylabel=r'$\Delta e=(E-E_{\rm TPQ})/L^2$')
    ax.legend(frameon=False)
    fig.savefig(output); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--fig1c-data', type=Path, default=ROOT / 'fig1c')
    p.add_argument('--supplement', type=Path, default=ROOT / 'fig13left')
    a = p.parse_args()
    if a.output.exists():
        p.error('choose a new output path')
    plot(a.fig1c_data, a.supplement, a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
