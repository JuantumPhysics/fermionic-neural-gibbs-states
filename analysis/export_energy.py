#!/usr/bin/env python3
"""Export thermal cooling energies from a NetKet-style JSON log to CSV."""
import argparse
import csv
import json
import sys
from pathlib import Path


def series(value, times=None):
    while isinstance(value, dict):
        if 'iters' in value and times is not None and value['iters'] != times:
            raise ValueError('Energy statistic iteration values differ')
        if 'real' in value:
            value = value['real']
        elif 'value' in value:
            value = value['value']
        else:
            raise ValueError('Unrecognized nested value: ' + ', '.join(value))
    return value


def read_energy_log(path, *, stage):
    """Read ham_t from a native log as plotting-ready records.

    Each record contains stage, time, beta (= 2*time), energy and sigma.
    The beta field for the work stage is its plotting coordinate, not an
    equilibrium inverse temperature. Repeated measurements are preserved;
    a missing Sigma is represented by None.
    """
    if stage not in ('work', 'cooling'):
        raise ValueError("stage must be 'work' or 'cooling'")
    data = json.loads(Path(path).read_text())['ham_t']
    mean = data['Mean']
    mean_real = mean.get('real', mean) if isinstance(mean, dict) else mean
    times = data.get('iters')
    if times is None and isinstance(mean_real, dict):
        times = mean_real.get('iters')
    if times is None:
        raise ValueError('No iteration values found for ham_t.Mean')
    energies = series(mean, times)
    sigma = data.get('Sigma')
    if isinstance(sigma, dict) and 'iters' in sigma and sigma['iters'] != times:
        raise ValueError('Energy and uncertainty iteration values differ')
    errors = series(sigma, times) if sigma is not None else [None] * len(times)
    if not (len(times) == len(energies) == len(errors)):
        raise ValueError('Energy, uncertainty and iteration lengths differ')
    return [{'stage': stage, 'time': t, 'beta': 2 * t, 'energy': e, 'sigma': s}
            for t, e, s in zip(times, energies, errors)]


def read_energy_run(run_dir):
    """Read the work and cooling logs of a completed run in order."""
    run_dir = Path(run_dir)
    return (read_energy_log(run_dir / 'tevo.log', stage='work') +
            read_energy_log(run_dir / 'tevo_part2.log', stage='cooling'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, help='cooling log, usually tevo_part2.log')
    parser.add_argument('output', type=Path)
    parser.add_argument('--overwrite', action='store_true', help='replace an existing output CSV')
    parser.add_argument(
        '--deduplicate-identical', action='store_true',
        help='collapse consecutive identical measurements at the same time; reject conflicting duplicates',
    )
    args = parser.parse_args()
    if args.log.resolve() == args.output.resolve():
        parser.error('output must not overwrite the original log')
    if args.output.exists() and not args.overwrite:
        parser.error('output already exists; choose another path or pass --overwrite')
    records = read_energy_log(args.log, stage='cooling')
    rows = [(r['time'], r['energy'], r['sigma']) for r in records]
    duplicates = sum(a[0] == b[0] for a, b in zip(rows, rows[1:]))
    if duplicates and not args.deduplicate_identical:
        print(f'Warning: {duplicates} consecutive repeated time(s); preserving all rows. '
              'Use --deduplicate-identical only to collapse identical boundary measurements.', file=sys.stderr)
    if args.deduplicate_identical:
        unique = []
        for row in rows:
            if unique and row[0] == unique[-1][0]:
                if row != unique[-1]:
                    raise ValueError(f'Conflicting energy or uncertainty at repeated time {row[0]}')
                continue
            unique.append(row)
        rows = unique
    with args.output.open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['beta', 'energy', 'sigma'])
        writer.writerows((2 * t, e, s) for t, e, s in rows)


if __name__ == '__main__':
    main()
