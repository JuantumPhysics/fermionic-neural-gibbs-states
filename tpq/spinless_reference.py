#!/usr/bin/env python3
"""Spinless t–V canonical/TPQ reference.

Dense diagonalization provides an exact trace for small systems. Sparse
imaginary-time propagation supports larger systems. Both TPQ estimates use the
squared norms of the unnormalized imaginary-time states as weights.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import jax
jax.config.update('jax_enable_x64', True)
import netket as nk
import numpy as np
import scipy
from scipy.linalg import eigh
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.operator import FermiHubbardJax
from tpq.sparse_tpq import sparse_tpq


def canonical_and_tpq(eigenvalues, betas, n_vectors, seed, bootstrap, bootstrap_seed):
    """Canonical trace and norm-weighted random-vector trace estimate.

    In an energy basis the distribution of complex Gaussian vectors is
    isotropic, so sampling there is equivalent to a fixed unitary rotation of
    site-basis starting vectors. Different NumPy and JAX RNGs are NOT claimed
    to reproduce the same samples. Ground-energy shifting avoids overflow.
    """
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(len(eigenvalues), n_vectors)) + 1j * rng.normal(size=(len(eigenvalues), n_vectors))
    raw /= np.linalg.norm(raw, axis=0, keepdims=True)
    probability = np.abs(raw)**2
    brng = np.random.default_rng(bootstrap_seed)
    rows = []
    for beta in betas:
        boltz = np.exp(-beta * (eigenvalues-eigenvalues[0]))
        exact = float((boltz @ eigenvalues)/boltz.sum())
        norms2 = boltz @ probability
        numerators = (boltz * eigenvalues) @ probability
        estimate = float(numerators.sum()/norms2.sum())
        samples = np.empty(bootstrap)
        for index in range(bootstrap):
            pick = brng.integers(0, n_vectors, size=n_vectors)
            samples[index] = numerators[pick].sum()/norms2[pick].sum()
        rows.append({'beta': float(beta), 'exact_energy': exact, 'tpq_energy': estimate,
                     'tpq_bootstrap_stderr': float(np.std(samples, ddof=1))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--Lx', type=int, default=2)
    parser.add_argument('--Ly', type=int, default=2)
    parser.add_argument('--n-fermions', type=int, default=2)
    parser.add_argument('--V', type=float, default=1.0)
    parser.add_argument('--t', type=float, default=1.0)
    parser.add_argument('--betas', default='0,0.5,1,2', help='Comma-separated nonnegative inverse temperatures')
    parser.add_argument('--n-vectors', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--bootstrap', type=int, default=200)
    parser.add_argument('--bootstrap-seed', type=int, default=5678)
    parser.add_argument('--method', choices=('dense', 'sparse'), default='dense',
                        help='dense exact trace or norm-tracked sparse TPQ')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='number of random vectors propagated together in sparse mode')
    parser.add_argument('--max-states', type=int, default=1024,
                        help='Dense Hilbert-dimension safety bound; larger values can require substantial memory')
    parser.add_argument('--out-prefix', required=True, help='New output prefix; writes .csv and .json')
    args = parser.parse_args()
    if args.Lx < 2 or args.Ly < 2 or not 0 <= args.n_fermions <= args.Lx * args.Ly:
        parser.error('Lx,Ly must be >=2 and n-fermions in the allowed range')
    if args.n_vectors < 2 or args.bootstrap < 2 or args.max_states < 1 or args.batch_size < 1:
        parser.error('n-vectors and bootstrap must be >=2; max-states and batch-size must be positive')
    if args.seed < 0 or args.bootstrap_seed < 0:
        parser.error('seeds must be nonnegative integers')
    try:
        betas = [float(x) for x in args.betas.split(',')]
    except ValueError:
        parser.error('betas must be comma-separated numbers')
    if not betas or not np.all(np.isfinite(betas)) or min(betas) < 0:
        parser.error('betas must be finite and nonnegative')
    if not np.isfinite(args.t) or not np.isfinite(args.V):
        parser.error('t and V must be finite')
    prefix = Path(args.out_prefix)
    csv_path, json_path = Path(str(prefix)+'.csv'), Path(str(prefix)+'.json')
    if csv_path.exists() or json_path.exists():
        parser.error('output already exists; choose a fresh --out-prefix')
    graph = nk.graph.Grid((args.Lx, args.Ly), pbc=True)
    hilbert = nk.hilbert.SpinOrbitalFermions(args.Lx * args.Ly, n_fermions=args.n_fermions)
    if args.method == 'dense' and hilbert.n_states > args.max_states:
        parser.error(f'Hilbert dimension {hilbert.n_states} exceeds --max-states={args.max_states}; '
                     'dense diagonalization can require substantial memory')
    ham = FermiHubbardJax(hilbert, graph, t=args.t, U=None, V=args.V)
    if args.method == 'dense':
        eig = np.asarray(eigh(np.asarray(ham.to_dense()), eigvals_only=True))
        rows = canonical_and_tpq(eig, betas, args.n_vectors, args.seed, args.bootstrap, args.bootstrap_seed)
    else:
        matrix = ham.to_sparse()
        if not sparse.issparse(matrix):
            matrix = matrix.to_bcoo()
            indices = np.asarray(matrix.indices)
            matrix = sparse.coo_matrix((np.asarray(matrix.data), (indices[:, 0], indices[:, 1])),
                                       shape=matrix.shape).tocsr()
        else:
            matrix = matrix.tocsr(copy=True)
        matrix.sum_duplicates()
        rows = sparse_tpq(matrix, betas, args.n_vectors, args.seed, args.bootstrap,
                          args.bootstrap_seed, batch_size=args.batch_size)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    meta = {'method': ('dense_exact_propagation_norm_weighted_trace' if args.method == 'dense'
                       else 'sparse_exponential_norm_weighted_trace'),
            'Lx': args.Lx, 'Ly': args.Ly,
            'n_fermions': args.n_fermions, 'V': args.V, 't': args.t,
            'hilbert_dimension': hilbert.n_states, 'edges': graph.n_edges, 'betas': betas,
            'n_vectors': args.n_vectors, 'batch_size': args.batch_size if args.method == 'sparse' else None,
            'seed': args.seed, 'bootstrap': args.bootstrap,
            'bootstrap_seed': args.bootstrap_seed, 'numpy': np.__version__,
            'scipy': scipy.__version__, 'netket': nk.__version__, 'jax': jax.__version__,
            'warning': 'NetKet periodic directions of length two follow its short-lattice convention.'}
    with json_path.open('x') as handle:
        json.dump(meta, handle, indent=2); handle.write('\n')
    print('Wrote', csv_path, 'and', json_path)
    for row in rows:
        exact_text = '' if row['exact_energy'] is None else f"exact {row['exact_energy']:.9g}, "
        print(f"β={row['beta']:g}: {exact_text}TPQ {row['tpq_energy']:.9g} ± {row['tpq_bootstrap_stderr']:.3g}")


if __name__ == '__main__':
    main()
