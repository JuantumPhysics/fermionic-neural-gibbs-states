#!/usr/bin/env python3
"""Plot Fig. 13 right: energy bias relative to TPQ excitation energy."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import math

from plot_fig13left import ROOT, derive as derive_left, read_csv


def relative_bias(energy, reference, ground):
    denominator = reference - ground
    if not all(math.isfinite(v) for v in (energy, reference, ground)):
        raise ValueError('relative bias requires finite energy values')
    if denominator == 0:
        raise ValueError('relative bias is undefined when TPQ energy equals E0')
    return (energy-reference) / denominator


def derive(fig1c, supplement):
    ground_rows = read_csv(fig1c / 'ground_state.csv')
    ground = {}
    for row in ground_rows:
        u = int(row['U'])
        if u in ground:
            raise ValueError(f'duplicate E0 for U={u}')
        ground[u] = float(row['energy'])
    rows = derive_left(fig1c, supplement)
    output = []
    for u, beta, en, sn, et, st, z in rows:
        if u not in ground:
            raise ValueError(f'missing E0 for U={u}')
        e0 = ground[u]
        output.append((u, beta, en, et, e0, relative_bias(en, et, e0)))
    return output


def export_data_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='new CSV file')
    p.add_argument('--fig1c-data', type=Path, default=ROOT / 'fig1c')
    p.add_argument('--supplement', type=Path, default=ROOT / 'fig13left')
    a = p.parse_args()
    rows = derive(a.fig1c_data, a.supplement)
    with a.output.open('x', newline='') as f:
        w = csv.writer(f); w.writerow(['U','beta','energy_nqs','energy_tpq','energy_ground','relative_bias']); w.writerows(rows)
    print(f'Wrote {len(rows)} relative biases to {a.output}')





def plot(fig1c, supplement, output):
    rows = derive(fig1c, supplement)
    fig, ax = plt.subplots(figsize=(4,3), constrained_layout=True)
    ax.axhline(0, color='black')
    for u in (4,2,1):
        group = [r for r in rows if r[0] == u]
        ax.scatter([r[1] for r in group], [r[5] for r in group], s=1, label=fr'$U={u}$')
    ax.set(xlim=(0,4), ylim=(-.05,1.1), xlabel=r'$\beta$',
           ylabel=r'$r_E=(E-E_{\rm TPQ})/(E_{\rm TPQ}-E_0)$')
    ax.legend(loc='upper left', frameon=False)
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
