#!/usr/bin/env python3
"""Check bridge weights against an independently enumerated finite kernel.

Includes a Hermitian graph with varying degrees and an isolated state. The
8,192 input states are independent draws, not a thermal NQS trajectory.
"""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from fidelity.src.blur import blurred_sample_general


def main():
    hi = nk.hilbert.Spin(s=.5, N=2)
    states = np.asarray(hi.all_states())
    matrix = np.array([[1., 1., 0., 0.], [1., 2., 1., 0.],
                       [0., 1., 3., 0.], [0., 0., 0., 4.]])
    op = nk.operator.LocalOperator(hi, matrix, (0, 1))
    p = np.array([.1, .2, .3, .4])
    adjacency = (matrix != 0) & ~np.eye(4, dtype=bool)
    degrees = adjacency.sum(axis=1)
    def apply(_, x):
        i = (x[..., 0] < 0).astype(jnp.int32)*2 + (x[..., 1] < 0).astype(jnp.int32)
        return .5*jnp.log(jnp.asarray(p)[i])

    rng = np.random.default_rng(42)
    x = states[rng.choice(4, size=8192, p=p)]
    sharding = NamedSharding(Mesh(np.array(jax.devices()), ('d',)), PartitionSpec('d', None))
    x = jax.device_put(x, sharding)
    for q in (0., .3, 1.):
        transition = np.zeros((4, 4))
        for i, degree in enumerate(degrees):
            if degree == 0:
                transition[i, i] = 1.
            else:
                transition[i, i] = 1-q
                transition[i, adjacency[i]] = q/degree
        proposal = p @ transition
        exact_weight = p/proposal
        # Both identities are exact finite sums, independent of random samples.
        assert np.isclose(np.sum(proposal*exact_weight), 1.)
        exact_eloc = matrix @ np.sqrt(p) / np.sqrt(p)
        np.testing.assert_allclose(np.sum(proposal*exact_weight*exact_eloc),
                                   np.sqrt(p) @ matrix @ np.sqrt(p), atol=1e-12)
        xp, w, eloc = blurred_sample_general(x, jax.random.PRNGKey(19), {}, q, apply, op, 256)
        xp, w, eloc = map(np.asarray, (xp, w, eloc))
        out_idx = (xp[:, 0] < 0).astype(int)*2 + (xp[:, 1] < 0).astype(int)
        assert np.all(np.isfinite(w)) and np.all(np.isfinite(eloc))
        np.testing.assert_allclose(w, exact_weight[out_idx], atol=1e-12)
        np.testing.assert_allclose(eloc.reshape(-1), exact_eloc[out_idx], atol=1e-12)
        counts = np.bincount(out_idx, minlength=4)
        np.testing.assert_allclose(counts/len(xp), proposal, atol=.02, rtol=0)
        if q == 0.:
            np.testing.assert_array_equal(xp, np.asarray(x))
            np.testing.assert_allclose(w, 1., atol=1e-12)
        print(f'q={q:g}: exact weights and local energies agree; frequencies={counts.tolist()}')
    print(f'bridge kernel passed on {jax.device_count()} CPU device(s); no NQS trajectory tested')


if __name__ == '__main__':
    main()
