#!/usr/bin/env python3
"""Check 2x2 dQMC against independent grand-canonical ED with finite-Δτ trace.

This diagnostic accounts for a size-two duplicate-bond quirk of the tested
SmoQyDQMC/JDQMCFramework versions. It is not an L>=3 energy-export recipe.
"""
import argparse
from pathlib import Path
import tomllib
import numpy as np
from scipy.linalg import expm


def independent_operators(U):
    """Construct Fock operators; each distinct 2x2 undirected edge occurs once."""
    n, dimension = 4, 256
    kinetic = np.zeros((dimension, dimension))
    interaction = np.zeros_like(kinetic)
    edges = {(0, 1), (0, 2), (1, 3), (2, 3)}
    for state in range(dimension):
        interaction[state, state] = U * sum(((state >> i & 1)-.5) *
                                             ((state >> (n+i) & 1)-.5) for i in range(n))
        for i, j in edges:
            for offset in (0, n):
                for source, dest in ((i+offset, j+offset), (j+offset, i+offset)):
                    if (state >> source & 1) and not (state >> dest & 1):
                        phase = (state & ((1 << source)-1)).bit_count()
                        new = state ^ (1 << source)
                        phase += (new & ((1 << dest)-1)).bit_count()
                        new |= 1 << dest
                        kinetic[new, state] -= (-1)**phase
    return kinetic, interaction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    cfg = tomllib.loads((args.run_dir/'run_config.toml').read_text())
    mode = cfg.get('mode')
    if mode not in ('free', 'interacting'):
        raise ValueError('Expected the packaged free or interacting mode')
    free = mode == 'free'
    expected = {'status':'completed', 'L':2, 'U':0. if free else 2., 'tprime':0., 'mu_initial':0.,
                'target_density':1., 'beta':1., 'delta_tau':.1, 'seed':37219,
                'N_therm':20 if free else 500, 'N_updates':100 if free else 5000,
                'N_bins':5 if free else 50}
    if any(cfg.get(key) != value for key,value in expected.items()):
        raise ValueError('Expected the completed fixed-seed 2x2 diagnostic')
    folders = list(args.run_dir.glob('complete_hubbard_square_*'))
    if len(folders) != 1:
        raise ValueError('Expected exactly one completed simulation directory')
    model = tomllib.loads((folders[0]/'model_summary.toml').read_text())
    if (model['HubbardModel']['shifted'] is not False or model['HubbardModel']['U_mean'] != [cfg['U']]
        or model['Geometry']['Lattice']['L'] != [2, 2]
        or model['TightBindingModel']['chemical_potential'] != 0.0
        or [h['t_mean'] for h in model['TightBindingModel']['hopping']] != [1.,1.,0.,0.]):
        raise ValueError('Unexpected Hamiltonian or interaction convention')
    values = {}
    for line in (folders[0]/'local_stats.csv').read_text().splitlines()[1:]:
        name, kind, ident, real, imag, std = line.split()
        values[(name, kind, int(ident))] = (float(real), float(std))
    globals_ = {}
    for line in (folders[0]/'global_stats.csv').read_text().splitlines()[1:]:
        name, real, imag, std = line.split()
        globals_[name] = float(real)
    if abs(globals_['chemical_potential']) > 1e-12 or abs(globals_['density']-1) > 1e-8:
        raise ValueError('Density tuning departed from the half-filled mu=0 setup')
    n = cfg['L'] ** 2
    # build_hopping_matrix! overwrites repeated bonds for L=2, but the
    # measurement sums both copies. Therefore this run's physical kinetic
    # energy is half the naive L^2 * sum of the reported hopping IDs.
    h1, h2 = (values[('hopping_energy', 'HOPPING_ID', i)] for i in (1,2))
    hub = values[('hubbard_energy','ORBITAL_ID',1)]
    measured_k = n * (h1[0]+h2[0]) / 2
    measured_v = n * hub[0]
    # Conservative bound (sum, not quadrature), since the two bin means can
    # be correlated. SmoQyDQMC output rounds to eight decimal places.
    error_k = n * (h1[1]+h2[1]) / 2
    error_v = n * hub[1]
    kinetic, interaction = independent_operators(cfg['U'])
    vals, vecs = np.linalg.eigh(kinetic+interaction)
    prob = np.exp(-cfg['beta']*(vals-vals.min())); prob /= prob.sum()
    thermal = lambda op: np.sum(prob*np.einsum('ij,ij->j',vecs.conj(),op@vecs).real)
    continuum_k, continuum_v = thermal(kinetic), thermal(interaction)
    rho = np.linalg.matrix_power(expm(-cfg['delta_tau']*kinetic) @
                                 expm(-cfg['delta_tau']*interaction),
                                 round(cfg['beta']/cfg['delta_tau']))
    finite_k = float(np.trace(rho@kinetic) / np.trace(rho))
    finite_v = float(np.trace(rho@interaction) / np.trace(rho))
    print(f'2x2 kinetic after duplicate-bond correction: {measured_k:.9f}; '
          f'finite-dt exact {finite_k:.9f}; continuous exact {continuum_k:.9f}; '
          f'conservative error ≤ {error_k:.6g}')
    print(f'2x2 shifted interaction: {measured_v:.9f}; finite-dt exact {finite_v:.9f}; '
          f'continuous exact {continuum_v:.9f}; reported error {error_v:.6g}')
    if abs(measured_k-finite_k) > 5*error_k+1e-6 or abs(measured_v-finite_v) > 5*error_v+1e-6:
        raise AssertionError('dQMC differs from finite-dt ED by more than this loose smoke-test bound')
    print(f'Single-seed {mode} small-system comparison passed; no convergence or coverage claim')


if __name__ == '__main__':
    main()
