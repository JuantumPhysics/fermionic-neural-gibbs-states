#!/usr/bin/env python3
"""Export conventional Hubbard energy from one completed SmoQyDQMC run.

This is a point estimate, without an invented uncertainty: directional hopping,
interaction and density estimators are correlated. See dqmc/README.md.
"""
import argparse
import csv
from pathlib import Path
import tomllib


def load_stats(path, local):
    with path.open() as handle:
        rows = list(csv.DictReader(handle, delimiter=' ', skipinitialspace=True))
    data = {}
    for row in rows:
        key = (row['MEASUREMENT'], int(row['ID'])) if local else row['MEASUREMENT']
        if key in data:
            raise ValueError(f'{path}: duplicate measurement {key}')
        data[key] = float(row['MEAN_R'])
    return data


def read_energy(folder):
    model = tomllib.loads((folder/'model_summary.toml').read_text())
    allowed = {'beta', 'dtau', 'L_tau', 'Geometry', 'TightBindingModel', 'HubbardModel'}
    if set(model) - allowed:
        raise ValueError('Unknown model terms in summary; refusing an incomplete energy')
    lattice = model['Geometry']['Lattice']['L']
    if len(lattice) != 2 or any(int(x) != x or x <= 0 for x in lattice):
        raise ValueError('Expected a two-dimensional positive-size lattice')
    if any(int(x) <= 2 for x in lattice):
        raise ValueError('Length-two periodic hopping measurements can double-count; '
                         'this exporter requires both lattice dimensions > 2')
    if model['Geometry']['Lattice']['periodic'] != [True, True]:
        raise ValueError('Only periodic lattices are supported by the hopping normalization')
    n_sites = int(lattice[0]*lattice[1])
    tb = model['TightBindingModel']
    hubbard = model['HubbardModel']
    if model['Geometry']['UnitCell']['orbitals'] != 1 or hubbard['U_orbital_ids'] != [1]:
        raise ValueError('Only a single interacting orbital per site is supported')
    onsite = tb['onsite_energy']
    if onsite['e_mean'] != [0.0] or onsite['e_std'] != [0.0]:
        raise ValueError('Only uniform zero on-site energy is supported')
    if len(hubbard['U_mean']) != 1 or hubbard['U_std'] != [0.0]:
        raise ValueError('Only uniform single-orbital Hubbard U is supported')
    bonds = tb['hopping']
    if not bonds or any(hop['t_std'] != 0.0 for hop in bonds):
        raise ValueError('Only non-random hopping is supported')
    hop_ids = [int(hop['HOPPING_ID']) for hop in bonds]
    if len(hop_ids) != len(set(hop_ids)):
        raise ValueError('Hopping IDs are not unique')
    local = load_stats(folder/'local_stats.csv', True)
    global_ = load_stats(folder/'global_stats.csv', False)
    density = global_['density']
    hopping = n_sites * sum(local[('hopping_energy', i)] for i in hop_ids)
    interaction = n_sites * local[('hubbard_energy', 1)]
    U = float(hubbard['U_mean'][0])
    shifted = bool(hubbard['shifted'])
    # SmoQyDQMC 1.0.26 shifted=false means U(n_up-1/2)(n_down-1/2).
    # Convert to the paper's U n_up n_down; exclude the grand-canonical -mu N.
    shift = 0.0 if shifted else U*n_sites*(density/2 - 0.25)
    return {'beta': float(model['beta']), 'delta_tau': float(model['dtau']),
            'Lx': int(lattice[0]), 'Ly': int(lattice[1]), 'U': U,
            'density': density, 'chemical_potential': global_['chemical_potential'],
            'hopping_energy': hopping, 'measured_hubbard_energy': interaction,
            'unshifted_interaction_correction': shift, 'energy': hopping+interaction+shift}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='completed simulation directory containing model and stats files')
    parser.add_argument('output', type=Path, help='new CSV file')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a fresh CSV path')
    values = read_energy(args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values))
        writer.writeheader(); writer.writerow(values)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
