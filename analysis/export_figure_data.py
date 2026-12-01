#!/usr/bin/env python3
"""Export a new thermal run to the NQS table schema used by paper plots."""
import argparse
import csv
import math
from pathlib import Path

import yaml

if __package__:
    from .export_energy import read_energy_log
else:
    from export_energy import read_energy_log


def rows_for_run(run_dir, figure):
    config = yaml.safe_load((run_dir / 'config.yaml').read_text())
    thermal = config['thermal']
    Lx, Ly = config['Lx'], config['Ly']
    spinless, particles = config['spinless'], config.get('n_per_spin')
    coupling = thermal['Vt']
    if figure == '1a':
        if (Lx, Ly, spinless) != (4, 4, True) or particles not in (None, 8) or float(coupling) != 1:
            raise ValueError('Fig. 1A requires the 4x4 spinless N=8, V=1 sector')
        beta0 = config.get('beta0')
        if beta0 is None:
            beta0 = thermal['beta']
        if float(beta0) not in (.25, .5, 1.):
            raise ValueError('Fig. 1A plots beta0 values 0.25, 0.5 and 1')
        header = ['run', 'beta0', 'stage', 'beta', 'energy', 'sigma']
    elif figure == '1b':
        if (Lx, Ly, spinless, particles) != (4, 4, True, 7) or float(coupling) != 6.5:
            raise ValueError('Fig. 1B requires the 4x4 spinless N=7, V=6.5 sector')
        header = ['stage', 'beta', 'energy', 'sigma']
    elif figure == '1c':
        if (Lx, Ly, spinless, particles) != (4, 4, False, 7):
            raise ValueError('Fig. 1C/13 requires the 4x4 spinful N_up=N_down=7 sector')
        if float(coupling) not in (1., 2., 4.):
            raise ValueError('Fig. 1C/13 contains U=1, 2 and 4')
        coupling = int(coupling)
        header = ['U', 'run', 'stage', 'beta', 'energy', 'sigma']
    elif figure == '2a':
        if (Lx, Ly, spinless) != (8, 8, False) or particles not in (26, 28):
            raise ValueError('Fig. 2A requires the 8x8 spinful N_up=N_down=26 or 28 sector')
        if (float(coupling), particles) not in ((2., 26), (2., 28), (4., 26), (6.5, 26)):
            raise ValueError('No matching U and particle-number panel in Fig. 2A')
        header = ['U', 'n_per_spin', 'run', 'stage', 'beta', 'energy', 'sigma']
    else:
        raise ValueError(f'Unsupported figure: {figure}')
    run = config.get('exp_name') or run_dir.name
    rows = []
    for stage, filename in [('work', 'tevo.log'), ('cooling', 'tevo_part2.log')]:
        path = run_dir / filename
        if not path.is_file():
            raise ValueError(f'Missing {stage} log: {path}')
        records = read_energy_log(path, stage=stage)
        if not records:
            raise ValueError(f'No energy measurements in {path}')
        for record in records:
            t, energy, sigma = (record[key] for key in ('time', 'energy', 'sigma'))
            if sigma is None:
                raise ValueError(f'Missing energy uncertainty in {path}')
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                       for x in (t, energy, sigma)):
                raise ValueError(f'Non-finite or missing energy data in {path}')
            if sigma < 0:
                raise ValueError(f'Negative energy uncertainty in {path}')
            point = [stage, record['beta'], energy, sigma]
            if figure == '1a': rows.append([run, beta0, *point])
            elif figure == '1b': rows.append(point)
            elif figure == '1c': rows.append([coupling, run, *point])
            else: rows.append([coupling, particles, run, *point])
    return header, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path, help='completed run directory containing config.yaml and both logs')
    p.add_argument('output', type=Path, help='new CSV; existing files are not overwritten')
    p.add_argument('--figure', choices=('1a', '1b', '1c', '2a'), required=True,
                   help='figure table schema; 1c is also used for Fig. 13')
    p.add_argument('--base-table', type=Path,
                   help='copy an existing matching NQS table and append this run')
    args = p.parse_args()
    header, rows = rows_for_run(args.run_dir, args.figure)
    if args.base_table is not None:
        if args.figure == '1b':
            p.error('Fig. 1B tables contain one trajectory; omit --base-table')
        with args.base_table.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != header:
                raise ValueError(f'Base table columns must be {header}')
            base = list(reader)
        run_column = header.index('run')
        run = str(rows[0][run_column]) if rows else ''
        if any(row['run'] == run for row in base):
            raise ValueError(f'Run {run!r} already occurs in the base table')
        rows = [[row[key] for key in header] for row in base] + rows
    with args.output.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {args.output}; work-stage beta is the plotting coordinate 2t.')


if __name__ == '__main__':
    main()
