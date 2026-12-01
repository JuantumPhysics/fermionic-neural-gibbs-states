#!/usr/bin/env python3
"""Plot an explicit Fig. 14 alternative using spatially averaged NQS means."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_fig14 import DATA, derive


def plot(folder, output):
    reference = derive(folder)
    with (folder / 'nqs_spatial.csv').open(newline='') as stream:
        spatial = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
    colors = plt.get_cmap('tab20').colors
    for i, u in enumerate((4, 2, 1)):
        ref = [r for r in reference if r[0] == u]
        points = [r for r in spatial if int(r['U']) == u]
        if [float(r['beta']) for r in points] != [r[1] for r in ref]:
            raise ValueError(f'U={u}: spatial and reference beta arrays differ')
        ax.scatter([float(r['beta']) for r in points],
                   [float(r['doublon_spatial_average']) for r in points], s=1, color=colors[i])
        ax.plot([r[1] for r in ref], [r[3] for r in ref], lw=3, color=colors[i], label=fr'$U={u}$')
    ax.set(xlim=(0, 4), ylim=(0, .209326171875), xlabel=r'$\beta$',
           ylabel=r'$\langle \hat d\rangle_\beta$')
    ax.set_title('Spatial-average NQS alternative', fontsize=9)
    ax.legend(frameon=False)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output path')
    plot(args.data_dir, args.output)


if __name__ == '__main__':
    main()
