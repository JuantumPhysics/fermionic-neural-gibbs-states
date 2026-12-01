"""Independent spinless reference checks: bit-basis ED, trace weights and seeds.

The 2x2 graph uses NetKet's single-edge convention; 3x3 uses ordinary square
periodicity. No paper-size computation or stochastic-convergence claim is made.
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax
jax.config.update('jax_enable_x64', True)
import netket as nk
import numpy as np
from scipy.linalg import expm

from src.operator import FermiHubbardJax
from tpq.spinless_reference import canonical_and_tpq


def independent_hamiltonian(L, N, V):
    """Construct -t hopping and V n_i n_j with explicit fermion bit signs."""
    bonds = set()
    for x in range(L):
        for y in range(L):
            i = x*L+y
            for nx, ny in (((x+1)%L, y), (x, (y+1)%L)):
                bonds.add(tuple(sorted((i, nx*L+ny))))
    states = [sum(1 << i for i in c) for c in itertools.combinations(range(L*L), N)]
    lookup = {state: i for i, state in enumerate(states)}
    matrix = np.zeros((len(states), len(states)))
    for col, state in enumerate(states):
        matrix[col, col] = V * sum((state >> i & 1)*(state >> j & 1) for i,j in bonds)
        for i, j in bonds:
            for source, dest in ((i,j),(j,i)):
                if (state >> source & 1) and not (state >> dest & 1):
                    phase = (state & ((1 << source)-1)).bit_count()
                    new = state ^ (1 << source)
                    phase += (new & ((1 << dest)-1)).bit_count()
                    new |= 1 << dest
                    matrix[lookup[new], col] -= (-1)**phase
    return matrix


def check_hamiltonians():
    for L, N, V in ((2,2,1.), (3,1,0.), (3,2,1.), (3,3,6.5)):
        independent = independent_hamiltonian(L, N, V)
        graph = nk.graph.Grid((L,L), pbc=True)
        hilbert = nk.hilbert.SpinOrbitalFermions(L*L, n_fermions=N)
        actual = np.asarray(FermiHubbardJax(hilbert, graph, t=1., U=None, V=V).to_dense())
        ref_eigs = np.linalg.eigvalsh(independent)
        actual_eigs = np.linalg.eigvalsh(actual)
        np.testing.assert_allclose(actual_eigs, ref_eigs, atol=1e-10, rtol=1e-10)
        betas = np.array([0., .2, .5, 1., 2.])
        ref_weights = np.exp(-betas[:,None] * (ref_eigs-ref_eigs[0]))
        exact = ref_weights @ ref_eigs / ref_weights.sum(axis=1)
        rows = canonical_and_tpq(actual_eigs, betas, 128, 1234, 50, 5678)
        np.testing.assert_allclose([r['exact_energy'] for r in rows], exact, atol=1e-10, rtol=1e-10)
        print(f'{L}x{L} N={N} V={V:g}: {len(ref_eigs)} eigenvalues, max difference '
              f'{np.max(np.abs(actual_eigs-ref_eigs)):.3g}', flush=True)


def check_norm_weights_and_sampling():
    h = independent_hamiltonian(2,2,1.)
    eig, vectors = np.linalg.eigh(h)
    seed, beta, count = 3721, .5, 256
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(len(eig),count)) + 1j*rng.normal(size=(len(eig),count))
    raw /= np.linalg.norm(raw,axis=0,keepdims=True)
    # Explicit site-basis e^{-βH/2}, rather than using the implementation's
    # eigenvalue-space weight calculation, on identical starting vectors.
    propagated = expm(-.5*beta*h) @ vectors @ raw
    expected = np.sum(np.einsum('ij,ij->j', propagated.conj(), h @ propagated).real) / np.sum(np.abs(propagated)**2)
    actual = canonical_and_tpq(eig, [beta], count, seed, 100, 481)[0]
    np.testing.assert_allclose(actual['tpq_energy'], expected, rtol=1e-12, atol=1e-12)
    a = canonical_and_tpq(eig, [.2,1.], count, seed, 100, 481)
    b = canonical_and_tpq(eig, [.2,1.], count, seed, 100, 481)
    assert a == b
    c = canonical_and_tpq(eig, [.2,1.], count, seed+1, 100, 481)
    assert any(x['tpq_energy'] != y['tpq_energy'] for x,y in zip(a,c))
    # Fixed-seed ensemble diagnostic: no asserted universal bootstrap calibration.
    vals, errs = [], []
    for k in range(64):
        row = canonical_and_tpq(eig, [.5], count, k, 100, 1000+k)[0]
        vals.append(row['tpq_energy']); errs.append(row['tpq_bootstrap_stderr'])
    vals, errs = np.array(vals), np.array(errs)
    exact = actual['exact_energy']
    print(f'64 seeds: exact={exact:.9g}, estimate mean={vals.mean():.9g}, '
          f'across-run std={vals.std(ddof=1):.4g}, mean bootstrap stderr={errs.mean():.4g}, '
          f'within ±1 stderr={np.count_nonzero(abs(vals-exact)<=errs)}/64', flush=True)
    assert abs(vals.mean()-exact) < 4*vals.std(ddof=1)/np.sqrt(len(vals))
    assert np.all(np.isfinite(errs)) and np.all(errs > 0)


if __name__ == '__main__':
    check_hamiltonians()
    check_norm_weights_and_sampling()
    print('Independent spinless spectra, thermal trace, weights and seed checks passed')
