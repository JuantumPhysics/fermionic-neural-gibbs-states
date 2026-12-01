"""Public non-NTK minSR versus an independently assembled weighted QGT.

Run unsharded on both tested NetKet stacks, or with two logical CPU devices
and NETKET_SHARDING=1 on the current stack. Importance weights sum to one.
"""
import unittest

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from fidelity.src.optimizer.minsr import minSR


class State:
    def __init__(self, complex_parameters=False):
        self.samples = jnp.array([[1., 0.], [0., 1.], [1., 1.], [-1., 1.],
                                  [.5, -1.], [1.5, 1.], [-.3, 1.2], [.2, .8]])
        self.parameters = {'w': (jnp.array([.2+.15j, -.1+.3j]) if complex_parameters
                                 else jnp.array([.2, -.1, .15, .3]))}
        self.model_state = {}
        self.n_samples, self.n_parameters, self.chunk_size = 8, 2 if complex_parameters else 4, 8
        if complex_parameters:
            self._apply_fun = lambda v, x: x @ v['params']['w']
        else:
            def model(v, x):
                w = v['params']['w']
                return (x @ w[:2] + .2*jnp.sin(x @ w[2:])
                        + 1j*(x @ w[2:] + .1*jnp.cos(x @ w[:2])))
            self._apply_fun = model


class NonNtkTest(unittest.TestCase):
    def test_weighted_unweighted_and_complex_parameter_conventions(self):
        d = jnp.array([.2+.1j, -.3+.05j, .1-.2j, 0+.05j, .12+.11j,
                       .2-.02j, -.05+.1j, -.27-.19j])
        for complex_parameters in (False, True):
            state = State(complex_parameters)
            if jax.device_count() > 1:
                mesh = Mesh(np.asarray(jax.devices()), ('S',))
                state.samples = jax.device_put(state.samples, NamedSharding(mesh, PartitionSpec('S', None)))
                d = jax.device_put(d, NamedSharding(mesh, PartitionSpec('S')))
            w = state.parameters['w']
            packed = jnp.r_[w.real, w.imag] if complex_parameters else w

            def outputs(z):
                params = z[:2] + 1j*z[2:] if complex_parameters else z
                y = state._apply_fun({'params': {'w': params}}, state.samples)
                return jnp.stack((y.real, y.imag), axis=-1)

            jac = np.asarray(jax.jacrev(outputs)(packed))
            target = np.stack((np.asarray(d.real), np.asarray(d.imag)), axis=-1)
            for pdf in (np.ones(8)/8, np.arange(1, 9, dtype=float)/36,
                        np.arange(0, 8, dtype=float)/28):
                design = (np.sqrt(pdf)[:, None, None] *
                          (jac - np.einsum('i,icp->cp', pdf, jac)[None, :, :])).reshape(-1, 4)
                rhs = (2*np.sqrt(pdf)[:, None]*target).reshape(-1)
                expected = design.T @ np.linalg.solve(design @ design.T + .1*np.eye(16), rhs)
                if complex_parameters:
                    expected = expected[:2] + 1j*expected[2:]
                for explicit in (False, True) if np.all(pdf == 1/8) else (True,):
                    with np.errstate(divide='ignore'):
                        weights = jnp.asarray(np.log(pdf)) if explicit else None
                    if weights is not None and jax.device_count() > 1:
                        weights = jax.device_put(weights, NamedSharding(mesh, PartitionSpec('S')))
                    for chunk in (8, 4):
                        # The non-NTK path takes Jacobian chunking from the state.
                        state.chunk_size = chunk
                        sr = minSR(state, solver=solve, diag_shift=.1, jacobian_mode='complex',
                                   use_ntk=False, chunk_size=chunk)
                        actual = sr(d, log_w=weights, samples=state.samples)['w']
                        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9,
                            err_msg=f'{complex_parameters=} {pdf=} {explicit=} {chunk=}')
                        if explicit:
                            # Fidelity produces weights by chain and sample.
                            actual_2d = sr(d.reshape(2, 4), log_w=weights.reshape(2, 4),
                                           samples=state.samples.reshape(2, 4, 2))['w']
                            np.testing.assert_allclose(actual_2d, expected, rtol=1e-9, atol=1e-9)

    def test_unsupported_options_raise(self):
        for option in ({'momentum': .9}, {'adaptive': .9}, {'proj_reg': .1}):
            with self.subTest(option=option), self.assertRaisesRegex(NotImplementedError, 'non-NTK'):
                minSR(State(), jacobian_mode='complex', use_ntk=False, **option)
            sr = minSR(State(), jacobian_mode='complex', use_ntk=False)
            setattr(sr, next(iter(option)), next(iter(option.values())))
            with self.subTest(mutated=option), self.assertRaisesRegex(NotImplementedError, 'non-NTK'):
                sr(jnp.zeros(8, dtype=complex), samples=sr.state.samples)


if __name__ == '__main__':
    unittest.main()
