"""Seeded sampled fidelity-driver comparison of NTK and non-NTK minSR.

Run unsharded from the package root with ``NETKET_SHARDING=0 PYTHONPATH=.
python tests/check_minsr_non_ntk_driver.py``. On NetKet 3.19 additionally set
``NETKET_EXPERIMENTAL_SHARDING=0``. This is a tiny wiring/convention check,
not an L=4 or convergence benchmark.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('NETKET_SHARDING', '0')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax.scipy.linalg import solve
import netket as nk
import numpy as np
import optax

from fidelity.src.driver.fidelity import InfidelityOptimizer
from fidelity.src.optimizer.minsr import minSR


class RecordingConditioner:
    """Observe inputs and updates while delegating the actual minSR call."""
    def __init__(self, inner):
        self.inner = inner
        self.calls = []
        self.step_count = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset(self):
        self.inner.reset()

    def __call__(self, residual, log_w=None, samples=None):
        update = self.inner(residual, log_w=log_w, samples=samples)
        if log_w is None or samples is None:
            raise AssertionError('Expected importance weights and their samples')
        self.calls.append((np.asarray(log_w), np.asarray(samples),
                           jax.tree.map(np.asarray, update)))
        return update


def run(use_ntk):
    hilbert = nk.hilbert.Spin(s=.5, N=3)
    model = nk.models.RBM(alpha=1, param_dtype=jnp.complex128)
    sampler = nk.sampler.MetropolisLocal(hilbert, n_chains=8, sweep_size=4)
    def state(seed, sampler_seed):
        return nk.vqs.MCState(sampler, model, n_samples=64, chunk_size=16,
                              seed=seed, sampler_seed=sampler_seed)
    psi, phi, source = state(41, 42), state(43, 44), state(45, 46)
    # Different source parameters produce nonuniform importance weights.
    source.parameters = jax.tree.map(lambda x: 20*x, source.parameters)
    conditioner = RecordingConditioner(minSR(
        psi, solver=solve, diag_shift=.1, jacobian_mode='complex',
        use_ntk=use_ntk, chunk_size=16))
    driver = InfidelityOptimizer(
        phi, optax.sgd(.01), variational_state=psi,
        min_sr_conditioner=conditioner, vstate_sampler=source,
        evolving_sampler=False, n_sigma_check=None)
    losses = []
    def record_loss(step, log, current):
        losses.append(complex(log['Infidelity'].mean))
        assert not current._do_backtrack
        return True
    driver.run(3, callback=record_loss, show_progress=False)
    return conditioner.calls, losses, psi.parameters


def main():
    ntk, ntk_losses, ntk_parameters = run(True)
    explicit, explicit_losses, explicit_parameters = run(False)
    assert len(ntk) == len(explicit) == 3
    np.testing.assert_allclose(ntk_losses, explicit_losses, atol=1e-11, rtol=1e-11)
    max_update_diff = 0.
    for a, b in zip(ntk, explicit):
        weights = np.exp(a[0])
        assert np.ptp(weights) > 1e-3, 'Importance weights must be nonuniform'
        np.testing.assert_allclose(weights.sum(), 1., atol=1e-12)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_allclose(a[0], b[0], atol=1e-12, rtol=1e-12)
        for left, right in zip(jax.tree.leaves(a[2]), jax.tree.leaves(b[2])):
            np.testing.assert_allclose(left, right, atol=1e-10, rtol=1e-10)
            max_update_diff = max(max_update_diff, float(np.max(np.abs(left-right))))
    max_parameter_diff = 0.
    for left, right in zip(jax.tree.leaves(ntk_parameters), jax.tree.leaves(explicit_parameters)):
        np.testing.assert_allclose(left, right, atol=1e-10, rtol=1e-10)
        max_parameter_diff = max(max_parameter_diff, float(np.max(np.abs(left-right))))
    print('Three sampled importance-weighted InfidelityOptimizer iterations agree: '
          f'maximum update difference {max_update_diff:.3g}, '
          f'final parameter difference {max_parameter_diff:.3g}')


if __name__ == '__main__':
    main()
