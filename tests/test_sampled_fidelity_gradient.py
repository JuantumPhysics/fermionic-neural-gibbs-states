"""Independent sampled-fidelity gradient and cache regression.

ExactSampler draws IID spins: the expected overlap and derivative are analytic.
This checks the sampled fidelity gradient for the non-minSR path.
"""
import unittest
import flax.linen as nn
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np
from fidelity.src.fidelity.sampled import infidelity_and_grad, infidelity


class ProductState(nn.Module):
    a: float

    @nn.compact
    def __call__(self, x):
        a = self.param('a', lambda key: jnp.array(self.a, dtype=jnp.float64))
        return a * jnp.sum(x, axis=-1)


class SampledFidelityTest(unittest.TestCase):
    def test_gradient_and_reusable_cache(self):
        n, a, b = 8, .2, -.2
        hilbert = nk.hilbert.Spin(s=.5, N=n)
        sampler = nk.sampler.ExactSampler(hilbert)
        psi = nk.vqs.MCState(sampler, ProductState(a), n_samples=16384,
                             seed=100, sampler_seed=1000)
        target = nk.vqs.MCState(sampler, ProductState(b), n_samples=16384,
                                seed=200, sampler_seed=2000)
        stats, grad, cache = infidelity_and_grad(psi, target, real_part=True, cv_coeff=None)
        exact_f = (np.cosh(a+b)**2/(np.cosh(2*a)*np.cosh(2*b)))**n
        exact_grad = -exact_f * 2*n * (np.tanh(a+b)-np.tanh(2*a))
        self.assertAlmostEqual(float(stats.mean), 1-exact_f, delta=.05)
        self.assertAlmostEqual(float(grad['a']), exact_grad, delta=.12)
        self.assertIn('y_samples', cache)
        previous_target_samples = np.asarray(cache['y_samples'])
        _, grad2, cache2 = infidelity_and_grad(psi, target, real_part=True,
                                               cv_coeff=None, cache=cache)
        np.testing.assert_array_equal(cache2['y_samples'], previous_target_samples)
        self.assertTrue(np.isfinite(float(grad2['a'])))
        # The non-gradient route shares the custom-VJP primal contract.
        result = infidelity(psi, target, real_part=True, cv_coeff=None)
        self.assertTrue(np.isfinite(float(result.mean)))


if __name__ == '__main__':
    unittest.main()
