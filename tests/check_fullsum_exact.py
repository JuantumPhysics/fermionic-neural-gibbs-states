"""Small deterministic checks of full-sum fidelity and fermionic energies.

Run from the package root: python tests/check_fullsum_exact.py
The 2x2 graph uses NetKet's short-lattice convention (see README).
"""
import os
import sys
from pathlib import Path

os.environ['NETKET_EXPERIMENTAL_SHARDING'] = '0'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np

from fidelity.src.fidelity.expect import infidelity, infidelity_and_grad
from src.operator import FermiHubbardJax, ThermofieldDoubledOperatorJax


def check_fidelity():
    hilbert = nk.hilbert.Qubit(2)
    model = nk.models.LogStateVector(hilbert, param_dtype=jnp.float64)
    psi = nk.vqs.FullSumState(hilbert, model, seed=1)
    phi = nk.vqs.FullSumState(hilbert, model, seed=2)
    theta = np.array([0.2, -0.4, 0.1, 0.6])
    target = np.array([-0.3, 0.5, -0.2, 0.1])
    psi.parameters = {'logstate': jnp.asarray(theta)}
    phi.parameters = {'logstate': jnp.asarray(target)}
    # A nontrivial diagonal operator exercises the propagated target, too.
    op = nk.operator.LocalOperator(hilbert, np.diag([1., 2.]), acting_on=[0])

    def independent_fidelity(weights):
        x = np.exp(weights)
        y = np.asarray(op.to_dense()) @ np.exp(target)
        return 1 - abs(np.vdot(x, y))**2 / (np.vdot(x, x) * np.vdot(y, y))

    try:
        infidelity(psi, phi, O=op, blur=0.5)
    except ValueError as exc:
        assert 'Blurring requires' in str(exc)
    else:
        raise AssertionError('Full-sum fidelity must not silently ignore blur')
    try:
        infidelity_and_grad(psi, phi, O=op, minSR=object())
    except NotImplementedError as exc:
        assert 'Full-sum fidelity does not implement minSR' in str(exc)
    else:
        raise AssertionError('Full-sum fidelity must not silently ignore minSR')
    stats = infidelity(psi, phi, O=op)
    gradient_stats, gradient, cache = infidelity_and_grad(psi, phi, O=op)
    assert 'Ustate_t' in cache
    assert not np.iscomplexobj(np.asarray(gradient['logstate']))
    expected = independent_fidelity(theta)
    np.testing.assert_allclose(stats.mean, expected, atol=1e-12)
    np.testing.assert_allclose(gradient_stats.mean, expected, atol=1e-12)
    np.testing.assert_allclose(stats.error_of_mean, 0, atol=1e-12)
    step = 1e-6
    fd = np.array([(independent_fidelity(theta + step*np.eye(4)[i]) -
                    independent_fidelity(theta - step*np.eye(4)[i]))/(2*step)
                   for i in range(4)])
    np.testing.assert_allclose(gradient['logstate'], fd, rtol=1e-6, atol=1e-8)

    # The main full-sum path uses NetKet SR, not minSR. Independently build
    # its exact weighted QGT for this log-state-vector model and compare the
    # preconditioned fidelity derivative with the same regularization/solver.
    probability = np.exp(2 * theta)
    probability /= probability.sum()
    qgt = np.diag(probability) - np.outer(probability, probability)
    shift, scale = 0.2, 1e-10
    regularized = qgt + shift*np.eye(4) + scale*np.diag(np.diag(qgt))
    expected_update = np.linalg.solve(regularized, fd)
    conditioner = nk.optimizer.SR(nk.optimizer.qgt.QGTJacobianDense,
                                 diag_shift=shift, diag_scale=scale,
                                 solver=jax.scipy.sparse.linalg.cg)
    actual_update = conditioner(psi, gradient, 0)['logstate']
    np.testing.assert_allclose(actual_update, expected_update, rtol=1e-6, atol=1e-8)


def check_complex_gradient():
    hilbert = nk.hilbert.Qubit(2)
    model = nk.models.LogStateVector(hilbert, param_dtype=jnp.complex128)
    psi = nk.vqs.FullSumState(hilbert, model, seed=1)
    phi = nk.vqs.FullSumState(hilbert, model, seed=2)
    theta = np.array([0.2+0.1j, -0.4+0.2j, 0.1-0.3j, 0.6+0.4j])
    target = np.array([-0.3+0.2j, 0.5, -0.2-0.1j, 0.1])
    psi.parameters = {'logstate': jnp.asarray(theta)}
    phi.parameters = {'logstate': jnp.asarray(target)}
    def loss(weights):
        x, y = np.exp(weights), np.exp(target)
        return float((1 - abs(np.vdot(x, y))**2 / (np.vdot(x, x)*np.vdot(y, y))).real)
    step = 1e-6
    basis = np.eye(4)
    real = np.array([(loss(theta+step*b)-loss(theta-step*b))/(2*step) for b in basis])
    imag = np.array([(loss(theta+1j*step*b)-loss(theta-1j*step*b))/(2*step) for b in basis])
    grad = infidelity_and_grad(psi, phi)[1]['logstate']
    np.testing.assert_allclose(grad, real + 1j*imag, rtol=1e-6, atol=1e-8)
    # With complex parameters and holomorphic=False, NetKet's real-coordinate
    # QGT has the same covariance block for each component in this model.
    probability = np.exp(2*theta.real)
    probability /= probability.sum()
    qgt = np.diag(probability) - np.outer(probability, probability)
    shift, scale = 0.2, 1e-10
    regularized = qgt + shift*np.eye(4) + scale*np.diag(np.diag(qgt))
    expected_update = np.linalg.solve(regularized, real + 1j*imag)
    conditioner = nk.optimizer.SR(nk.optimizer.qgt.QGTJacobianDense,
                                 diag_shift=shift, diag_scale=scale,
                                 holomorphic=False, solver=jax.scipy.sparse.linalg.cg)
    actual_update = conditioner(psi, {'logstate': grad}, 0)['logstate']
    np.testing.assert_allclose(actual_update, expected_update, rtol=1e-6, atol=1e-8)


def check_energy(spinless):
    graph = nk.graph.Grid((2, 2), pbc=True)
    if spinless:
        hilbert = nk.hilbert.SpinOrbitalFermions(4, n_fermions=2)
        interaction = 1.25
    else:
        hilbert = nk.hilbert.SpinOrbitalFermions(4, s=0.5, n_fermions_per_spin=(1, 1))
        interaction = 3.0
    ham = FermiHubbardJax(hilbert, graph, t=1, U=None if spinless else interaction,
                          V=interaction if spinless else None)
    # Build the comparison independently using NetKet's second-quantized
    # creation, annihilation and number operators, not FermiHubbardJax.
    fermion = nk.operator.fermion
    spins = [None] if spinless else [-1, 1]
    reference = 0
    for spin in spins:
        for i, j in graph.edges():
            reference -= (fermion.create(hilbert, i, sz=spin) * fermion.destroy(hilbert, j, sz=spin) +
                          fermion.create(hilbert, j, sz=spin) * fermion.destroy(hilbert, i, sz=spin))
            if spinless:
                reference += interaction * fermion.number(hilbert, i) * fermion.number(hilbert, j)
    if not spinless:
        for i in range(graph.n_nodes):
            reference += interaction * fermion.number(hilbert, i, sz=-1) * fermion.number(hilbert, i, sz=1)
    dense = np.asarray(reference.to_dense())
    np.testing.assert_allclose(np.asarray(ham.to_dense()), dense, atol=1e-12)
    model = nk.models.LogStateVector(hilbert, param_dtype=jnp.float64)
    state = nk.vqs.FullSumState(hilbert, model, seed=3)
    state.parameters = {'logstate': jnp.linspace(-0.3, 0.3, hilbert.n_states)}
    vector = np.asarray(state.to_array())
    expected = np.vdot(vector, dense @ vector).real
    np.testing.assert_allclose(state.expect(ham).mean, expected, atol=1e-10)
    np.testing.assert_allclose(state.expect(ham).error_of_mean, 0, atol=1e-12)
    # Check the doubled-space operator used by both thermal and ground-state
    # code against H acting only on the physical factor in the enumerated basis.
    doubled = nk.hilbert.DoubledHilbert(hilbert)
    configurations = np.asarray(doubled.all_states())
    physical = {tuple(x): i for i, x in enumerate(np.asarray(hilbert.all_states()))}
    split = hilbert.size
    indices = np.array([physical[tuple(x[:split])] for x in configurations])
    aux = configurations[:, split:]
    same_aux = np.all(aux[:, None, :] == aux[None, :, :], axis=-1)
    expected_doubled = dense[np.ix_(indices, indices)] * same_aux
    np.testing.assert_allclose(np.asarray(ThermofieldDoubledOperatorJax(ham).to_dense()),
                               expected_doubled, atol=1e-12)


if __name__ == '__main__':
    check_fidelity()
    check_complex_gradient()
    check_energy(spinless=True)
    check_energy(spinless=False)
    print('Full-sum fidelity, gradient and spinless/spinful energies agree with independent calculations')
