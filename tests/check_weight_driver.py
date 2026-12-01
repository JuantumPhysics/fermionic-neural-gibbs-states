"""Exercise logged weight diagnostics in an actual sampled fidelity driver."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np
import json
import tempfile
from pathlib import Path
from fidelity.src.driver import InfidelityOptimizer
from check_importance_estimator import Product, Capture


def run(weighted, clip, diagnostics=True):
    h = nk.hilbert.Spin(s=.5, N=8)
    psi = nk.vqs.MCState(nk.sampler.ExactSampler(h), Product(.2), n_samples=1024,
                         seed=1, sampler_seed=2)
    phi = nk.vqs.MCState(nk.sampler.ExactSampler(h), Product(-.2), n_samples=1024,
                         seed=3, sampler_seed=4)
    q = None
    if weighted:
        q = nk.vqs.MCState(nk.sampler.ExactSampler(h, machine_pow=1), Product(.2),
                           n_samples=1024, seed=5, sampler_seed=6)
    observations = []
    opt = InfidelityOptimizer(phi, nk.optimizer.Sgd(.01), variational_state=psi,
        min_sr_conditioner=Capture(), is_unitary=True, real_part=True,
        cv_coeff=None, vstate_sampler=q, clip=clip, save_aux=True,
        log_weight_diagnostics=diagnostics)
    def inspect(step, data, driver):
        observations.append((dict(data), dict(driver._aux_fid)))
        return True
    from fidelity.src.driver import weight_diagnostics as diagnostic_module
    original = diagnostic_module.weight_diagnostics
    def unexpected_reduction(_aux):
        raise AssertionError('weight reductions must not run when diagnostics are disabled')
    if not diagnostics:
        diagnostic_module.weight_diagnostics = unexpected_reduction
    try:
        with tempfile.TemporaryDirectory(prefix='finiteT-weight-log-') as temp:
            path = str(Path(temp) / 'fit')
            opt.run(n_iter=2, out=path, callback=inspect, show_progress=False)
            stored = json.loads(Path(path + '.log').read_text())
            if diagnostics and clip is not None:
                assert 'weight_ess_x' in stored and 'weight_ess_y' in stored
                assert 'n_clipped_x' in stored and 'n_clipped_y' in stored
                assert all(isinstance(v, (float, int)) for v in stored['weight_ess_x']['value'])
                assert all(isinstance(v, (float, int)) for v in stored['weight_ess_y']['value'])
            if not diagnostics or (not weighted and clip is None):
                assert 'weight_ess_x' not in stored and 'weight_ess_y' not in stored
    finally:
        diagnostic_module.weight_diagnostics = original
    data, aux = observations[0]
    if not weighted and clip is None:
        assert not any(k.startswith('weight_ess_') or k.startswith('n_clipped_') for k in data)
    elif diagnostics:
        for side in ('x', 'y'):
            w = aux.get(f'log_w_{side}_corr', aux.get(f'log_w_{side}'))
            if w is not None:
                a = np.exp(np.asarray(w))
                expected = a.sum()**2 / np.sum(a*a)
                assert not jnp.iscomplexobj(data[f'weight_ess_{side}'])
                np.testing.assert_allclose(data[f'weight_ess_{side}'], expected, rtol=1e-10)
            if f'n_clipped_{side}' in aux:
                assert int(data[f'n_clipped_{side}']) == int(aux[f'n_clipped_{side}'])
    return [(float(d['Infidelity'].mean), np.asarray(a['log_w_x_corr']))
            for d, a in observations] if clip is not None else None


if __name__ == '__main__':
    run(False, None)
    run(True, None)
    with_logs = run(True, .5)
    without_logs = run(True, .5, diagnostics=False)
    for (loss1, logw1), (loss2, logw2) in zip(with_logs, without_logs):
        np.testing.assert_equal(loss1, loss2)
        np.testing.assert_array_equal(logw1, logw2)
    print(f'Actual fidelity driver weight logs passed on {jax.device_count()} CPU device(s)')
