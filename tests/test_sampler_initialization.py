"""Particle-number invariants for physical and doubled sampler initialization."""
import unittest
from dataclasses import dataclass, replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import netket as nk

from src.sampler.initialization import initialize_diagonal_samples, initialize_physical_samples


@dataclass(frozen=True)
class SamplerState:
    σ: object
    log_prob: object

    def replace(self, **kwargs):
        return replace(self, **kwargs)


class FakeState:
    def __init__(self, hilbert, samples):
        self.hilbert = hilbert
        self.samples = samples
        self.sampler_state = SamplerState(samples, jnp.zeros(samples.shape[0]))
        self.sampler = SimpleNamespace(machine_pow=2)
        self.variables = {}
        self.chunk_size = 32
        self.reset_count = 0

    def _apply_fun(self, variables, samples):
        return jnp.zeros(samples.shape[0])

    def reset(self):
        self.reset_count += 1


class SamplerInitializationTest(unittest.TestCase):
    def test_spinless_physical_odd_and_even_preserved(self):
        for n in (7, 8):
            with self.subTest(n=n):
                hi = nk.hilbert.SpinOrbitalFermions(16, n_fermions=n)
                samples = hi.random_state(jax.random.PRNGKey(123), size=32)
                vs = FakeState(hi, samples)
                self.assertIs(initialize_physical_samples(vs), vs)
                np.testing.assert_array_equal(vs.sampler_state.σ, samples)
                np.testing.assert_array_equal(np.asarray(vs.sampler_state.σ).sum(-1), n)
                self.assertEqual(vs.reset_count, 0)

    def test_doubled_diagonal_preserves_each_particle_sector(self):
        for n in (7, 8):
            with self.subTest(n=n):
                hi = nk.hilbert.SpinOrbitalFermions(16, n_fermions=n)
                physical = hi.random_state(jax.random.PRNGKey(123), size=32)
                auxiliary = hi.random_state(jax.random.PRNGKey(456), size=32)
                vs = FakeState(None, jnp.concatenate((physical, auxiliary), axis=-1))
                initialize_diagonal_samples(vs)
                result = np.asarray(vs.sampler_state.σ)
                np.testing.assert_array_equal(result[:, :16], physical)
                np.testing.assert_array_equal(result[:, 16:], physical)
                np.testing.assert_array_equal(result[:, :16].sum(-1), n)
                np.testing.assert_array_equal(result[:, 16:].sum(-1), n)
                self.assertEqual(vs.reset_count, 1)

    def test_physical_spinful_retains_previous_copy_behavior(self):
        hi = nk.hilbert.SpinOrbitalFermions(16, s=0.5, n_fermions_per_spin=(7, 7))
        samples = hi.random_state(jax.random.PRNGKey(789), size=32)
        vs = FakeState(hi, samples)
        initialize_physical_samples(vs)
        result = np.asarray(vs.sampler_state.σ)
        np.testing.assert_array_equal(result[:, :16], np.asarray(samples)[:, :16])
        np.testing.assert_array_equal(result[:, 16:], np.asarray(samples)[:, :16])
        self.assertEqual(vs.reset_count, 1)


if __name__ == '__main__':
    unittest.main()
