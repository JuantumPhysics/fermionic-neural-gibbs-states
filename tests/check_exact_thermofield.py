"""Compare exact thermal traces to the doubled-state expectation machinery.

A dense exact H is diagonalized and the purification exp(-βH/2) is explicitly
constructed. This tests state ordering and thermal expectation normalization;
it does not test convergence of the neural ansatz or of the dynamics optimizer.
The 2×2 lattice uses NetKet's short-lattice bond convention.
"""
import os
import sys
from pathlib import Path
os.environ.setdefault('NETKET_SHARDING', '0')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np
from src.operator import FermiHubbardJax, ThermofieldDoubledOperatorJax


def check(spinless, beta):
    graph = nk.graph.Grid((2, 2), pbc=True)
    hilbert = (nk.hilbert.SpinOrbitalFermions(4, n_fermions=2) if spinless else
               nk.hilbert.SpinOrbitalFermions(4, s=0.5, n_fermions_per_spin=(1, 1)))
    ham = FermiHubbardJax(hilbert, graph, t=1., U=None if spinless else 4.,
                          V=1. if spinless else None)
    matrix = np.asarray(ham.to_dense())
    eig, vec = np.linalg.eigh(matrix)
    # Matrix entries in the enumerated physical basis; global scale cancels.
    amp = (vec * np.exp(-0.5 * beta * (eig - eig[0]))) @ vec.T.conj()
    # An orthogonal change of auxiliary basis leaves the physical density
    # matrix unchanged and avoids exact zero amplitudes in this logarithmic model.
    auxiliary_rotation, _ = np.linalg.qr(np.random.default_rng(812).normal(size=amp.shape))
    amp = amp @ auxiliary_rotation
    doubled = nk.hilbert.DoubledHilbert(hilbert)
    configurations = np.asarray(doubled.all_states())
    lookup = {tuple(x): i for i, x in enumerate(np.asarray(hilbert.all_states()))}
    np_idx = np.array([lookup[tuple(x[:hilbert.size])] for x in configurations])
    na_idx = np.array([lookup[tuple(x[hilbert.size:])] for x in configurations])
    weights = amp[np_idx, na_idx]
    if np.any(np.abs(weights) < 1e-14):
        raise AssertionError('Test requires a beta with nonzero purification entries')
    # Complex logarithms retain fermionic signs in amplitudes.
    logs = np.log(weights.astype(np.complex128))
    # Explicit tiny-state lookup avoids relying on NetKet's LogStateVector
    # constrained-Hilbert searchsorted, which fails inside the current JAX
    # manual sharding context. The comparison does not use the NQS model.
    def apply_fun(variables, x):
        matches = jnp.all(x[..., None, :] == jnp.asarray(configurations), axis=-1)
        return variables['params']['logstate'][jnp.argmax(matches, axis=-1)]
    vs = nk.vqs.FullSumState(doubled, apply_fun=apply_fun,
                              variables={'params': {'logstate': jnp.asarray(logs)}},
                              chunk_size=128)
    direct = np.vdot(weights, weights).real
    np.testing.assert_allclose(vs.to_array(), weights / np.sqrt(direct), rtol=1e-11, atol=1e-11)
    stats = vs.expect(ThermofieldDoubledOperatorJax(ham))
    probability = np.exp(-beta * (eig - eig[0])); probability /= probability.sum()
    expected = probability @ eig
    np.testing.assert_allclose(stats.mean, expected, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(stats.error_of_mean, 0., atol=1e-12)
    print(f'{"spinless" if spinless else "spinful"}: beta={beta}, exact energy {expected:.12g}, full-sum energy {stats.mean}')


if __name__ == '__main__':
    for beta in (0.5, 1.0):
        check(False, beta)
        check(True, beta)
