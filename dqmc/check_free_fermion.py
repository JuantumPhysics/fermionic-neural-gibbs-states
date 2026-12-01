#!/usr/bin/env python3
"""Validate the local U=0 smoke output against the exact free-fermion trace."""
import argparse
import math
from pathlib import Path
import tomllib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run_dir', type=Path, help='smoke output directory, not the nested complete directory')
args = parser.parse_args()
config = tomllib.loads((args.run_dir/'run_config.toml').read_text())
if not (config['status'] == 'completed' and config['U'] == 0.0 and config['tprime'] == 0.0 and
        config['mu_initial'] == 0.0 and config['target_density'] == 1.0):
    raise ValueError('Expected the completed noninteracting half-filled smoke setup')
folders = list(args.run_dir.glob('complete_hubbard_square_*'))
if len(folders) != 1:
    raise ValueError('Expected exactly one completed simulation folder')
folder = folders[0]
model = tomllib.loads((folder/'model_summary.toml').read_text())
if model['HubbardModel']['U_mean'] != [0.0]:
    raise ValueError('Expected zero Hubbard interaction')
if model['Geometry']['Lattice']['L'] != [4, 4] or model['beta'] != 0.2:
    raise ValueError('Expected the 4×4, beta=0.2 free smoke configuration')
if model['TightBindingModel']['chemical_potential'] != 0.0:
    raise ValueError('Expected chemical potential zero')
if [hop['t_mean'] for hop in model['TightBindingModel']['hopping']] != [1.0, 1.0, 0.0, 0.0]:
    raise ValueError('Expected unit nearest-neighbor hopping and zero next-neighbor hopping')
measurements = {}
for line in (folder/'local_stats.csv').read_text().splitlines()[1:]:
    label, kind, identifier, real, imag, std = line.split()
    measurements[(label, kind, int(identifier))] = float(real)
L, beta = config['L'], config['beta']
# Exactly the two nearest-neighbour hopping IDs defined in the source.
measured = L*L*sum(measurements[('hopping_energy', 'HOPPING_ID', i)] for i in (1, 2))
energies = [-2*(math.cos(2*math.pi*x/L)+math.cos(2*math.pi*y/L))
            for x in range(L) for y in range(L)]
# Two spin species; μ=0 in the U=0 half-filled grand-canonical model.
exact = 2*sum(e/(1+math.exp(beta*e)) for e in energies)
print(f'U=0 total kinetic energy: dQMC {measured:.9f}, exact {exact:.9f}, absolute difference {abs(measured-exact):.3g}')
# The stats file prints only eight digits after the decimal point.
if abs(measured-exact) > 1e-6:
    raise AssertionError('dQMC and exact free-fermion energies differ')
