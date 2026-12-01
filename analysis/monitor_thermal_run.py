#!/usr/bin/env python3
"""Summarize saved work/cooling measurements and individual projection logs.

This is read-only. Running JSON logs may be incomplete or stale because the
simulation flushes them periodically. Log losses are sampled estimators and
the last logged iteration need not be the selected final projection state.
"""
import argparse
import json
import math
from pathlib import Path


def series(value):
    """Unwrap NetKet JSON series, including complex-real encoding."""
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        if 'real' in value:
            return series(value['real'])
        if 'value' in value:
            return series(value['value'])
    return []


def fmt(value):
    if value is None:
        return '?'
    if isinstance(value, (int, float)):
        return f'{value:.6g}' if math.isfinite(value) else str(value)
    return str(value)


def load(path):
    try:
        with path.open() as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        print(f'  unavailable or incomplete: {path}: {error}')
        return None


def measurements(path, label):
    if not path.exists():
        print(f'{label}: no saved log yet')
        return
    data = load(path)
    if data is None:
        return
    observable = data.get('ham_t', {})
    mean = series(observable.get('Mean'))
    times = series(data.get('t', {}))
    errors = series(observable.get('Sigma'))
    rhat = series(observable.get('R_hat'))
    print(f'{label}: {len(mean)} logged energy measurements')
    for index, value in enumerate(mean):
        time = times[index] if index < len(times) else None
        error = errors[index] if index < len(errors) else None
        rh = rhat[index] if index < len(rhat) else None
        print(f'  t={fmt(time):>10} E={fmt(value):>12} sigma={fmt(error):>10} Rhat={fmt(rh)}')


def projections(directory):
    paths = sorted(directory.glob('inner_t*_op*.log'))
    print(f'projections: {len(paths)} saved logs (shared work/cooling directory)')
    print('  file                                      records     initial       last      sigma  backtracks   ESS_x   ESS_y  clipped_x/y')
    for path in paths:
        data = load(path)
        if data is None:
            continue
        stats = data.get('Infidelity', {})
        values = series(stats.get('Mean'))
        errors = series(stats.get('Sigma'))
        backtracks = series(data.get('backtrack'))
        ess_x = series(data.get('weight_ess_x'))
        ess_y = series(data.get('weight_ess_y'))
        clipped_x = series(data.get('n_clipped_x'))
        clipped_y = series(data.get('n_clipped_y'))
        count = sum(x is True for x in backtracks)
        print(f'  {path.name:40} {len(values):7} {fmt(values[0] if values else None):>11}'
              f' {fmt(values[-1] if values else None):>10} {fmt(errors[-1] if errors else None):>10}'
              f' {count if backtracks else "?":>11} {fmt(ess_x[-1] if ess_x else None):>7}'
              f' {fmt(ess_y[-1] if ess_y else None):>7}'
              f' {fmt(clipped_x[-1] if clipped_x else None)}/{fmt(clipped_y[-1] if clipped_y else None)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='experiment directory containing config.yaml and tevo logs')
    args = parser.parse_args()
    if not args.run.is_dir():
        parser.error('run must be an existing experiment directory')
    print('Work time is not equilibrium beta. Cooling beta is 2*t only when configured that way.')
    print('Values are recorded estimates; compare independent checkpoints and references before interpreting them.')
    measurements(args.run / 'tevo.log', 'work')
    measurements(args.run / 'tevo_part2.log', 'cooling')
    projections(args.run / 'tevo')
    print('A log may be stale while running; last loss is not necessarily the retained state.')
    print('Weight ESS measures weight concentration only; it does not account for correlated samples.')


if __name__ == '__main__':
    main()
