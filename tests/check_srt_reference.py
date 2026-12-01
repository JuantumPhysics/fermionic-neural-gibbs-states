"""Check a fixed, unsharded minSR update against a small reference problem.

Run in a configured JAX/NetKet environment: python tests/check_srt_reference.py
This checks one optimizer call, not a complete stochastic simulation.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['NETKET_EXPERIMENTAL_SHARDING'] = '0'

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from fidelity.src.optimizer.minsr import srt_onthefly


def logpsi(variables, samples):
    weights = variables['params']['w']
    return samples @ weights[:2] + 1j * (samples @ weights[2:])


def solve(matrix, vector):
    return jnp.linalg.solve(matrix, vector)


def main():
    params = {'w': jnp.array([0.2, -0.1, 0.15, 0.3])}
    samples = jnp.array([[1., 0.], [0., 1.], [1., 1.], [-1., 1.]])
    residual = jnp.array([0.2+0.1j, -0.3+0.05j, 0.1-0.2j, 0.0+0.05j])
    updates, *_ = srt_onthefly(logpsi, residual, params, {}, samples,
                              diag_shift=0.1, solver_fn=solve,
                              mode='complex', chunk_size=None)
    np.testing.assert_allclose(np.asarray(updates['w']),
                               [0.127450980392, -0.264705882353,
                                -0.161764705882, -0.279411764706],
                               rtol=1e-8, atol=1e-8)
    print('Reference minSR update matches')


if __name__ == '__main__':
    main()
