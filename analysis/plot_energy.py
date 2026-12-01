#!/usr/bin/env python3
"""Plot a cooling-energy CSV created by export_energy.py."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--overwrite', action='store_true', help='replace an existing plot')
    args = parser.parse_args()
    if args.csv.resolve() == args.output.resolve():
        parser.error('output must not overwrite the input CSV')
    if args.output.exists() and not args.overwrite:
        parser.error('output already exists; choose another path or pass --overwrite')
    with args.csv.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('The CSV contains no energy measurements')
    beta = [float(row['beta']) for row in rows]
    energy = [float(row['energy']) for row in rows]
    errors = [float(row['sigma']) if row['sigma'] else None for row in rows]
    fig, ax = plt.subplots()
    ax.plot(beta, energy, marker='o')
    valid = [i for i, error in enumerate(errors)
             if error is not None and math.isfinite(error) and error >= 0]
    if valid:
        ax.errorbar([beta[i] for i in valid], [energy[i] for i in valid],
                    yerr=[errors[i] for i in valid], fmt='none', capsize=2)
    ax.set(xlabel=r'Inverse temperature $\beta$', ylabel='Energy')
    fig.tight_layout()
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == '__main__':
    main()
