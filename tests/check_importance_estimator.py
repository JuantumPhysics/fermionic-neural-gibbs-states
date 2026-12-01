"""Check importance-weighted fidelity interface and IID convergence analytically.

Run with NETKET_SHARDING=0; this is a product-spin diagnostic, not a fermion
trajectory. Every replicate uses 4096 independent x and 4096 target samples.
"""
import flax.linen as nn
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np

from fidelity.src.fidelity.sampled import infidelity_and_grad


class Product(nn.Module):
    a: float

    @nn.compact
    def __call__(self, x):
        a = self.param('a', lambda key: jnp.array(self.a, dtype=jnp.float64))
        return a*jnp.sum(x, axis=-1)


class Capture:
    _old_updates = None
    _old_second_moment = None

    def __call__(self, de, log_w=None, samples=None):
        self.de, self.log_w, self.samples = map(np.asarray, (de, log_w, samples))
        return {'a': jnp.asarray(0.)}


def main():
    n, a, b, count = 8, .2, -.2, 4096
    h = nk.hilbert.Spin(s=.5, N=n)
    p = nk.sampler.ExactSampler(h, machine_pow=2)
    q = nk.sampler.ExactSampler(h, machine_pow=1)
    exact_f = (np.cosh(a+b)**2/(np.cosh(2*a)*np.cosh(2*b)))**n
    exact_grad = -exact_f*2*n*(np.tanh(a+b)-np.tanh(2*a))
    exact_qgt = n / np.cosh(2*a)**2
    values, gradients, ess, metrics = [], [], [], []
    for rep in range(16):
        psi = nk.vqs.MCState(p, Product(a), n_samples=count, seed=10+rep, sampler_seed=100+rep)
        phi = nk.vqs.MCState(p, Product(b), n_samples=count, seed=200+rep, sampler_seed=300+rep)
        proposal = nk.vqs.MCState(q, Product(a), n_samples=count, seed=400+rep, sampler_seed=500+rep)
        cap = Capture()
        stats, _, cache, aux = infidelity_and_grad(
            psi, phi, real_part=True, cv_coeff=None, minSR=cap,
            psi_sampler=proposal, return_aux=True)
        sx = cap.samples.sum(axis=-1)
        sy = np.asarray(cache['y_samples']).reshape(-1, n).sum(axis=-1)
        weights = np.exp(cap.log_w)
        ratio = np.exp((b-a)*sx)
        target_mean = np.exp((a-b)*sy).mean()
        f = np.sum(weights*ratio)*target_mean
        centered = sx-np.sum(weights*sx)
        grad = -2*target_mean*np.sum(weights*centered*ratio)
        metric = np.sum(weights*centered**2)
        # Verify the public implementation's preconditioner input,
        # not merely a second formula applied to synthetic arrays.
        np.testing.assert_allclose(weights.sum(), 1., atol=1e-12)
        np.testing.assert_allclose(float(stats.mean), 1-f, atol=1e-12)
        np.testing.assert_allclose(2*np.sum(weights*centered*cap.de.real), grad, atol=1e-11)
        values.append(1-f); gradients.append(grad); metrics.append(metric)
        ess.append(1/np.sum(weights**2))
    for name, data, truth in [('infidelity', values, 1-exact_f),
                              ('gradient', gradients, exact_grad),
                              ('QGT', metrics, exact_qgt)]:
        mean, sem = np.mean(data), np.std(data, ddof=1)/np.sqrt(len(data))
        print(f'{name}: mean={mean:.9g}, replicate SEM={sem:.4g}, exact={truth:.9g}')
        if abs(mean-truth) > 5*sem + .002:
            raise AssertionError(f'{name} does not agree with its analytic value')
    print(f'ESS range: {min(ess):.1f} to {max(ess):.1f} of {count}')
    # Validate both post-clipping weight arrays directly on sampled inputs.
    psi = nk.vqs.MCState(p, Product(a), n_samples=count, seed=1500, sampler_seed=1600)
    phi = nk.vqs.MCState(p, Product(b), n_samples=count, seed=1700, sampler_seed=1800)
    proposal = nk.vqs.MCState(q, Product(a), n_samples=count, seed=1900, sampler_seed=2000)
    cap = Capture()
    _, _, _, aux = infidelity_and_grad(psi, phi, real_part=True, cv_coeff=None,
        minSR=cap, psi_sampler=proposal, clip=.5, return_aux=True)
    for side in ('x', 'y'):
        corrected = np.exp(np.asarray(aux[f'log_w_{side}_corr']))
        assert int(aux[f'n_clipped_{side}']) > 0
        np.testing.assert_allclose(corrected.sum(), 1., atol=1e-12)
        np.testing.assert_array_equal(corrected == 0, ~np.asarray(aux[f'keep_{side}']))
    print('Actual importance and target post-clip weights normalize and match masks')

    # Exercise non-unitary O as in imaginary-time propagation: the target-side
    # samples follow |phi|² and need their own |O phi / phi|² weights.
    from netket.operator import spin
    operator = (2 + .3 * spin.sigmaz(h, 0)).to_jax_operator()
    states = np.asarray(h.all_states())
    sums = states.sum(axis=-1)
    pa, pb = np.exp(a*sums), np.exp(b*sums)
    transformed = (2 + .3*states[:, 0])*pb
    exact_nonunitary_f = np.dot(pa, transformed)**2/(np.dot(pa,pa)*np.dot(transformed,transformed))
    exact_nonunitary = 1-exact_nonunitary_f
    nonunitary = []
    for rep in range(12):
        psi = nk.vqs.MCState(p, Product(a), n_samples=count, seed=3000+rep, sampler_seed=3100+rep)
        phi = nk.vqs.MCState(p, Product(b), n_samples=count, seed=3200+rep, sampler_seed=3300+rep)
        proposal = nk.vqs.MCState(q, Product(a), n_samples=count, seed=3400+rep, sampler_seed=3500+rep)
        cap = Capture()
        stats, _, cache, aux = infidelity_and_grad(psi, phi, O=operator, O_unitary=False,
            real_part=True, cv_coeff=None, minSR=cap, psi_sampler=proposal, return_aux=True)
        x = cap.samples.reshape(-1, n)
        y = np.asarray(cache['y_samples']).reshape(-1, n)
        wx, wy = np.exp(cap.log_w), np.exp(np.asarray(aux['log_w_y']).ravel())
        ox, oy = 2+.3*x[:, 0], 2+.3*y[:, 0]
        f1 = np.sum(wx*ox*np.exp((b-a)*x.sum(axis=-1)))
        f2 = np.sum(wy/oy*np.exp((a-b)*y.sum(axis=-1)))
        np.testing.assert_allclose(float(stats.mean), 1-f1*f2, atol=1e-12)
        np.testing.assert_allclose(wy.sum(), 1., atol=1e-12)
        nonunitary.append(float(stats.mean))
    m, sem = np.mean(nonunitary), np.std(nonunitary, ddof=1)/np.sqrt(len(nonunitary))
    print(f'Non-unitary weighted fidelity: mean={m:.9g}, replicate SEM={sem:.4g}, exact={exact_nonunitary:.9g}')
    assert abs(m-exact_nonunitary) <= 5*sem + .002
    # Check the optional uncertainty diagnostic reads the actual estimator's
    # unscaled local ratios and weights with the correct x/y chain shapes.
    from analysis.fidelity_uncertainty_diagnostic import two_sample_fidelity_uncertainty
    diagnostic = two_sample_fidelity_uncertainty(
        np.exp(np.asarray(aux['log_F1_x'])), np.exp(np.asarray(aux['log_w_x'])),
        np.exp(np.asarray(aux['log_F2_y'])), np.exp(np.asarray(aux['log_w_y'])))
    np.testing.assert_allclose(diagnostic['infidelity'], float(stats.mean), atol=1e-12)
    assert diagnostic['error_x'] > 0 and diagnostic['error_y'] > 0
    print('Offline two-sample diagnostic matches the actual fidelity-estimator mean')


if __name__ == '__main__':
    main()
