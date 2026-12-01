#!/usr/bin/env python3
"""Export an NQS ground-state optimization log; this is not an exact E0."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys


def component(data, fallback_iters, label):
    """Read a scalar series, retaining and checking all explicit iteration axes."""
    axes = []
    if fallback_iters is not None:
        axes.append(fallback_iters)
    while isinstance(data, dict):
        if 'iters' in data:
            axes.append(data['iters'])
        if 'value' not in data:
            raise ValueError(f'{label}: expected a value series')
        data = data['value']
    if not isinstance(data, list):
        raise ValueError(f'{label}: expected a list of values')
    if not axes:
        raise ValueError(f'{label}: no iteration axis found')
    if any(axis != axes[0] for axis in axes[1:]):
        raise ValueError(f'{label}: conflicting iteration axes')
    if len(axes[0]) != len(data):
        raise ValueError(f'{label}: iteration and value lengths differ')
    return axes[0], data


def extract(log):
    data = log['Energy']
    mean = data['Mean']
    real = mean.get('real') if isinstance(mean, dict) and 'real' in mean else mean
    iters, energies = component(real, data.get('iters'), 'Energy.Mean.real')
    if not iters:
        raise ValueError('Energy has no measurements')
    def optional(value, label):
        if value is None:
            return [None] * len(iters)
        axis, values = component(value, data.get('iters'), label)
        if axis != iters:
            raise ValueError(f'{label}: iteration axis differs from mean')
        return values
    imag = optional(mean.get('imag') if isinstance(mean, dict) else None, 'Energy.Mean.imag')
    sigma = optional(data.get('Sigma'), 'Energy.Sigma')
    for name, values in (('iteration', iters), ('energy', energies), ('imaginary energy', imag), ('sigma', sigma)):
        for value in values:
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f'{name}: expected numeric values or null')
    return list(zip(iters, energies, imag, sigma))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, help='NQS optimization log, usually gs_doubled.log')
    parser.add_argument('output', type=Path, help='new CSV path')
    parser.add_argument('--plot', type=Path, help='optional new PNG/PDF/etc. path')
    args = parser.parse_args()
    destinations = [args.output] + ([args.plot] if args.plot else [])
    paths = [p.resolve() for p in destinations]
    if args.log.resolve() in paths or len(set(paths)) != len(paths) or any(p.exists() for p in destinations):
        parser.error('choose distinct, nonexistent output paths; the input log is never overwritten')
    rows = extract(json.loads(args.log.read_text()))
    if any(a[0] == b[0] for a, b in zip(rows, rows[1:])):
        print('Warning: repeated consecutive iterations are preserved; inspect restart boundaries.', file=sys.stderr)
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        x, y = [r[0] for r in rows], [r[1] for r in rows]
        fig, ax = plt.subplots()
        ax.plot(x, y, marker='o', markersize=2)
        valid = [r for r in rows if r[3] is not None and math.isfinite(r[3]) and r[3] >= 0]
        if valid:
            ax.errorbar([r[0] for r in valid], [r[1] for r in valid], yerr=[r[3] for r in valid],
                        fmt='none', capsize=2)
        ax.set(xlabel='Optimization iteration', ylabel='NQS energy estimate')
        fig.tight_layout()
        fig.savefig(args.plot)
        plt.close(fig)
    with args.output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('iteration', 'energy_real', 'energy_imag', 'sigma'))
        writer.writerows(rows)


if __name__ == '__main__':
    main()
