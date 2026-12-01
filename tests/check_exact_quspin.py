#!/usr/bin/env python3
"""Compare small spinful Hubbard exact thermodynamics in NetKet and QuSpin.

Requires two tested environments, since QuSpin need not be installed with NetKet:
  python tests/check_exact_quspin.py --netket-python /path/to/netket/python \
    --quspin-python /path/to/quspin/python

Uses a 3x3 periodic graph with one particle of each spin. It deliberately avoids
size-two periodic-bond ambiguities. This is an exact finite-system Hamiltonian
and thermodynamics check, not a converged NQS or TPQ stochastic benchmark.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BETAS = np.array([0.0, 0.2, 0.5, 1.0, 2.0])
L = 3
U = 4.0


def thermal(matrix, double):
    vals, vecs = np.linalg.eigh(np.asarray(matrix))
    diag_double = np.real(np.sum(vecs.conj() * (double @ vecs), axis=0))
    # Shift before exponentiation to avoid overflow without changing ratios.
    weights = np.exp(-BETAS[:, None] * (vals - vals[0]))
    weights /= weights.sum(axis=1, keepdims=True)
    return vals, weights @ vals, weights @ diag_double


def worker_netket(out):
    import jax
    jax.config.update('jax_enable_x64', True)
    import netket as nk
    from src.operator import FermiHubbardJax
    graph = nk.graph.Grid((L, L), pbc=True)
    hilbert = nk.hilbert.SpinOrbitalFermions(L * L, s=0.5, n_fermions_per_spin=(1, 1))
    h = FermiHubbardJax(hilbert, graph, t=1, U=U, V=None)
    fermion = nk.operator.fermion
    double = sum(fermion.number(hilbert, i, sz=-1) * fermion.number(hilbert, i, sz=1)
                 for i in range(L * L))
    vals, energies, doubles = thermal(h.to_dense(), double.to_dense())
    np.savez(out, eigenvalues=vals, energies=energies, doubles=doubles,
             edges=np.asarray(graph.edges()))
    print('NetKet', nk.__version__, 'Hilbert dimension', hilbert.n_states, 'edges', graph.n_edges)


def worker_quspin(out):
    import quspin
    from quspin.basis import spinful_fermion_basis_general
    from tpq import gs, tpq_hubbard_quspin as tpq
    basis = spinful_fermion_basis_general(L * L, Nf=(1, 1))
    h, _, double, n = gs.build_hubbard(L, L, 1.0, U, 0.0, basis)
    h_tpq, obs, _ = tpq.build_hubbard(L, L, 1.0, U, 0.0, basis)
    np.testing.assert_allclose(h.toarray(), h_tpq.toarray(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(double.toarray(), obs['Double'].toarray(), atol=1e-12, rtol=1e-12)
    vals, energies, doubles = thermal(h.toarray(), double.toarray())
    ground = gs.solve_block(L, L, 1.0, U, 0.0, Nup=1, Ndn=1,
                            double_forbidden=False)
    np.testing.assert_allclose(ground['E0'], vals[0], atol=1e-10, rtol=1e-10)
    np.savez(out, eigenvalues=vals, energies=energies, doubles=doubles,
             edges=np.asarray(gs.make_neighbors_pbc(L,L)[1]))
    print('QuSpin', quspin.__version__, 'Hilbert dimension', basis.Ns, 'forward bonds', len(gs.make_neighbors_pbc(L,L)[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--netket-python')
    parser.add_argument('--quspin-python')
    parser.add_argument('--worker', choices=('netket', 'quspin'))
    parser.add_argument('--out')
    args = parser.parse_args()
    if args.worker:
        if not args.out:
            parser.error('--worker requires --out')
        (worker_netket if args.worker == 'netket' else worker_quspin)(args.out)
        return
    if not args.netket_python or not args.quspin_python:
        parser.error('provide --netket-python and --quspin-python')
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='finiteT-exact-quspin-') as tmp:
        files = [Path(tmp) / 'netket.npz', Path(tmp) / 'quspin.npz']
        for python, label, out in zip((args.netket_python, args.quspin_python), ('netket', 'quspin'), files):
            subprocess.run([python, str(Path(__file__).resolve()), '--worker', label, '--out', str(out)],
                           check=True, cwd=ROOT, env=env)
        with np.load(files[0]) as a, np.load(files[1]) as b:
            for key in ('eigenvalues', 'energies', 'doubles'):
                delta = np.max(np.abs(a[key] - b[key]))
                print(f'{key}: max abs difference {delta:.3g}', flush=True)
                np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=1e-10)
            print('beta, exact energy, total double occupancy')
            for row in zip(BETAS, a['energies'], a['doubles']):
                print(' '.join(f'{v:.12g}' for v in row))
    print('Both QuSpin builders and NetKet agree on the complete spectrum and canonical traces.')


if __name__ == '__main__':
    main()
