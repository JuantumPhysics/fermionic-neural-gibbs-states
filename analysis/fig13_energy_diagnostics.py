#!/usr/bin/env python3
"""Generate Fig. 13 energy diagnostics from NQS and reference data."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

if __package__:
    from .plot_fig13left import tpq_knots
else:
    from plot_fig13left import tpq_knots

DATA = Path(__file__).resolve().parents[1] / 'data'


def packaged_reference(u):
    ref_beta, ref_energy, ref_sigma = tpq_knots(DATA / 'fig1c', DATA / 'fig13left', u)
    with (DATA / 'fig1c' / 'ground_state.csv').open(newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if int(r['U']) == u]
    if len(rows) != 1:
        raise ValueError(f'U={u}: expected exactly one packaged ground-state energy')
    return ref_beta, ref_energy, ref_sigma, float(rows[0]['energy'])


def diagnostics(beta, energy, sigma, ref_beta, ref_energy, ref_sigma, ground_energy, n_sites,
                *, allow_extrapolation=False):
    """Compute the z-score using cubic interpolation of the reference data."""
    beta, energy, sigma = map(lambda x: np.asarray(x, dtype=float), (beta, energy, sigma))
    ref_beta, ref_energy, ref_sigma = map(lambda x: np.asarray(x, dtype=float),
                                          (ref_beta, ref_energy, ref_sigma))
    if beta.ndim != 1 or not (beta.shape == energy.shape == sigma.shape) or beta.size == 0:
        raise ValueError('NQS beta, energy and sigma must be nonempty equal-length vectors')
    if ref_beta.ndim != 1 or not (ref_beta.shape == ref_energy.shape == ref_sigma.shape) or ref_beta.size < 4:
        raise ValueError('Cubic TPQ interpolation requires at least four reference points')
    if not all(np.isfinite(a).all() for a in (beta, energy, sigma, ref_beta, ref_energy, ref_sigma)):
        raise ValueError('All beta, energy and uncertainty values must be finite')
    if np.any(sigma < 0) or np.any(ref_sigma < 0) or n_sites <= 0 or not np.isfinite(ground_energy):
        raise ValueError('Uncertainties must be nonnegative, ground energy finite, and number of sites positive')
    order = np.argsort(ref_beta)
    ref_beta, ref_energy, ref_sigma = ref_beta[order], ref_energy[order], ref_sigma[order]
    if np.any(np.diff(ref_beta) <= 0):
        raise ValueError('TPQ beta values must be distinct')
    if not allow_extrapolation and (np.any(beta < ref_beta[0]) or np.any(beta > ref_beta[-1])):
        raise ValueError('NQS beta lies outside TPQ data; supply --allow-extrapolation explicitly if intended')
    def interpolate(values):
        return interp1d(ref_beta, values, kind='cubic', bounds_error=not allow_extrapolation,
                        fill_value='extrapolate' if allow_extrapolation else np.nan)(beta)
    ref = interpolate(ref_energy)
    ref_err = interpolate(ref_sigma)
    if np.any(ref_err < 0):
        raise ValueError('Cubic interpolation produced a negative TPQ uncertainty; inspect the reference data')
    combined = np.hypot(sigma, ref_err)
    z = np.divide(energy-ref, combined, out=np.full(beta.shape, np.nan), where=combined != 0)
    excitation = ref-ground_energy
    relative = np.divide(energy-ref, excitation, out=np.full(beta.shape, np.nan), where=excitation != 0)
    return ref, ref_err, z, (energy-ref)/n_sites, relative


def read_columns(path, columns):
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f'{path}: no data rows')
    try:
        return [np.asarray([float(row[name]) for row in rows]) for name in columns]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f'{path}: expected numeric columns {columns}') from error


def validate_reference_metadata(tpq_path, ground_path, n_sites):
    """Check shared reference metadata, when recorded; NQS CSV has none."""
    def rows(path):
        with path.open(newline='') as handle:
            return list(csv.DictReader(handle))
    tpq, ground = rows(tpq_path), rows(ground_path)
    if not tpq or len(ground) != 1:
        raise ValueError('TPQ must be nonempty and ground-state CSV must contain exactly one row')
    for field in ('U', 'Lx', 'Ly', 't', 'mu', 'double_forbidden', 'Nup', 'Ndn'):
        reference = ground[0].get(field)
        values = [row.get(field) for row in tpq]
        if reference not in (None, '') and all(value not in (None, '') for value in values):
            try:
                numeric_reference = float(reference)
                numeric_values = [float(value) for value in values]
            except (TypeError, ValueError) as error:
                raise ValueError(f'Non-numeric metadata for {field}') from error
            if any(value != numeric_reference for value in numeric_values):
                raise ValueError(f'TPQ and ground-state metadata disagree for {field}')
    for label, record in (('TPQ', tpq[0]), ('ground-state', ground[0])):
        if record.get('Lx') not in (None, '') and record.get('Ly') not in (None, ''):
            if float(record['Lx']) * float(record['Ly']) != n_sites:
                raise ValueError(f'{label} lattice size does not match --n-sites')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nqs', type=Path, required=True, help='CSV from analysis/export_energy.py')
    parser.add_argument('--tpq', type=Path, help='TPQ CSV with beta,E,E_err columns')
    parser.add_argument('--ground-state', type=Path, help='single-row ground-state CSV with E0')
    parser.add_argument('--packaged-u', type=int, choices=(1, 2, 4), help='use packaged 4x4 reference data for this U')
    parser.add_argument('--n-sites', type=int, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    parser.add_argument('--allow-extrapolation', action='store_true', help='enable cubic extrapolation')
    args = parser.parse_args()
    if args.packaged_u is not None:
        if args.tpq is not None or args.ground_state is not None:
            parser.error('--packaged-u cannot be combined with --tpq or --ground-state')
        if args.n_sites != 16:
            parser.error('--packaged-u requires --n-sites 16')
        reference_paths = (DATA / 'fig1c' / 'tpq.csv', DATA / 'fig13left' / 'tpq_supplement.csv',
                           DATA / 'fig1c' / 'ground_state.csv')
    else:
        if args.tpq is None or args.ground_state is None:
            parser.error('supply both --tpq and --ground-state, or use --packaged-u')
        reference_paths = (args.tpq, args.ground_state)
    output = args.output_prefix.with_name(args.output_prefix.name + '_diagnostics.csv')
    image = args.output_prefix.with_name(args.output_prefix.name + '_diagnostics.png')
    inputs = {path.resolve() for path in (args.nqs, *reference_paths)}
    if any(path.resolve() in inputs or path.exists() for path in (output, image)):
        parser.error('output already exists or matches an input; choose a fresh output prefix')
    beta, energy, sigma = read_columns(args.nqs, ('beta', 'energy', 'sigma'))
    if args.packaged_u is not None:
        ref_beta, ref_energy, ref_sigma, ground_energy = packaged_reference(args.packaged_u)
    else:
        validate_reference_metadata(args.tpq, args.ground_state, args.n_sites)
        ref_beta, ref_energy, ref_sigma = read_columns(args.tpq, ('beta', 'E', 'E_err'))
        ground, = read_columns(args.ground_state, ('E0',))
        if len(ground) != 1:
            raise ValueError('Ground-state CSV must contain exactly one row')
        ground_energy = ground[0]
    ref, ref_err, z, difference, relative = diagnostics(beta, energy, sigma, ref_beta, ref_energy,
                                                        ref_sigma, ground_energy, args.n_sites,
                                                        allow_extrapolation=args.allow_extrapolation)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('beta', 'nqs_energy', 'nqs_sigma', 'tpq_energy', 'tpq_sigma',
                         'ground_energy', 'n_sites', 'z_score', 'energy_difference_per_site',
                         'relative_excitation_bias'))
        writer.writerows((b, e, s, r, rs, ground_energy, args.n_sites, zz, d, re)
                         for b, e, s, r, rs, zz, d, re in zip(beta, energy, sigma, ref, ref_err,
                                                               z, difference, relative))
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 8), constrained_layout=True)
    for ax, y, label in zip(axes, (z, difference, relative),
                             ('z-score', 'Energy difference per site', 'Relative excitation bias')):
        ax.axhline(0, color='black', lw=.7)
        ax.plot(beta, y, '.', markersize=2)
        ax.set_ylabel(label)
    axes[-1].set_xlabel(r'$\beta$')
    fig.savefig(image)
    plt.close(fig)


if __name__ == '__main__':
    main()
