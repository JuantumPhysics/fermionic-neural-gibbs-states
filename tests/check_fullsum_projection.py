"""Check exact-state SR projection convergence against explicit matrix evolution.

This uses a fully expressive four-amplitude toy state, not the fermion ansatz.
It tests one time step and demonstrates the effect of a finite iteration count.
Run on one CPU; NetKet's LogStateVector sharded lookup is a separate limitation.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('NETKET_SHARDING', '0')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np
from scipy.linalg import expm

from fidelity.src.driver.qdynamics import QDynamics


def run(n_iter, output):
    hilbert = nk.hilbert.Qubit(2)
    model = nk.models.LogStateVector(hilbert, param_dtype=complex)
    state = nk.vqs.FullSumState(hilbert, model, seed=123)
    state.parameters = {'logstate': jnp.array([.1+.2j, -.2+.1j, .3-.1j, -.2-.4j])}
    ham = (nk.operator.spin.sigmaz(hilbert, 0) + .3*nk.operator.spin.sigmax(hilbert, 1)).to_jax_operator()
    matrix = np.asarray(ham.to_dense())
    initial = np.asarray(state.to_array())
    dt = .05
    c1, c2 = (1+1j)/2, (1-1j)/2
    target = (np.eye(4)-dt*c2*matrix) @ (np.eye(4)-dt*c1*matrix) @ initial
    target /= np.linalg.norm(target)
    exact = expm(-dt*matrix) @ initial
    exact /= np.linalg.norm(exact)
    conditioner = nk.optimizer.SR(nk.optimizer.qgt.QGTJacobianDense, diag_shift=.001, holomorphic=False)
    driver = QDynamics(ham, state, dt=dt, optimizer=nk.optimizer.Sgd(.03),
                       preconditioner=conditioner, propagation_type='imag',
                       keep_best=True, random_noise=None, method_kwargs={'n_sigma_check': None})
    driver._advance_step(n_iter=n_iter, out=str(output), show_inner_progress=False)
    actual = np.asarray(state.to_array())
    return 1-abs(np.vdot(target, actual))**2, 1-abs(np.vdot(exact, actual))**2


with tempfile.TemporaryDirectory(prefix='finiteT-sr-projection-') as directory:
    short, short_exact = run(10, Path(directory) / 'short')
    long, long_exact = run(100, Path(directory) / 'long')
    assert short > 5e-4, short
    assert long < 1e-7, long
    assert long < short / 1000, (short, long)
    print(f'SR full-sum projection infidelity: 10 steps {short:.3g}, 100 steps {long:.3g}; '
          f'against exact exponential: {short_exact:.3g}, {long_exact:.3g}')

    # Test accumulated imaginary-time evolution against an explicit product of
    # the same two TRE factors as well as the exact matrix exponential.
    hilbert = nk.hilbert.Qubit(2)
    state = nk.vqs.FullSumState(hilbert, nk.models.LogStateVector(hilbert, param_dtype=complex), seed=123)
    state.parameters = {'logstate': jnp.array([.1+.2j, -.2+.1j, .3-.1j, -.2-.4j])}
    ham = (nk.operator.spin.sigmaz(hilbert, 0) + .3*nk.operator.spin.sigmax(hilbert, 1)).to_jax_operator()
    matrix = np.asarray(ham.to_dense())
    initial = np.asarray(state.to_array())
    step = .025
    factor = (np.eye(4) - step*(1-1j)/2*matrix) @ (np.eye(4) - step*(1+1j)/2*matrix)
    target = np.linalg.matrix_power(factor, 10) @ initial
    target /= np.linalg.norm(target)
    exact = expm(-.25*matrix) @ initial
    exact /= np.linalg.norm(exact)
    driver = QDynamics(ham, state, dt=step, optimizer=nk.optimizer.Sgd(.1),
                       preconditioner=nk.optimizer.SR(nk.optimizer.qgt.QGTJacobianDense,
                                                      diag_shift=.001, holomorphic=False),
                       propagation_type='imag', keep_best=True, random_noise=None,
                       method_kwargs={'n_sigma_check': None})
    for _ in range(10):
        driver._advance_step(n_iter=100, out=str(Path(directory) / 'evolution'), show_inner_progress=False)
        driver._step_count += 1
    actual = np.asarray(state.to_array())
    tre_infidelity = 1-abs(np.vdot(target, actual))**2
    exact_infidelity = 1-abs(np.vdot(exact, actual))**2
    assert tre_infidelity < 1e-10, tre_infidelity
    assert exact_infidelity < 1e-8, exact_infidelity
    print(f'Ten-step full-sum evolution infidelity: TRE product {tre_infidelity:.3g}, '
          f'exact exponential {exact_infidelity:.3g}')
