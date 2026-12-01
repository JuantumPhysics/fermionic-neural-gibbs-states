"""Check global weight ESS and post-clipping selection on one/two CPUs."""
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from fidelity.src.driver.weight_diagnostics import weight_ess, weight_diagnostics


def main():
    devices = np.array(jax.devices())
    mesh = Mesh(devices, ('device',))
    sharding = NamedSharding(mesh, PartitionSpec('device'))
    weights = np.array([.1, .2, .3, .4, .4, .3, .2, .1])
    logw = jax.device_put(jnp.log(weights), sharding)
    expected = weights.sum()**2 / np.sum(weights**2)
    for candidate in (logw, logw.astype(jnp.complex128)):
        result = weight_ess(candidate)
        assert not jnp.iscomplexobj(result)
        np.testing.assert_allclose(result, expected, rtol=1e-12)
    post = weights.copy()
    post[:2] = 0
    post /= post.sum()
    postlog = jax.device_put(jnp.where(post > 0, jnp.log(post), -jnp.inf), sharding)
    out = weight_diagnostics({'log_w_x': logw, 'log_w_x_corr': postlog,
                              'log_w_y': logw, 'n_clipped_x': jnp.array(2)})
    assert not jnp.iscomplexobj(out['weight_ess_x']) and not jnp.iscomplexobj(out['weight_ess_y'])
    np.testing.assert_allclose(out['weight_ess_x'], 1/np.sum(post**2), rtol=1e-12)
    np.testing.assert_allclose(out['weight_ess_y'], expected, rtol=1e-12)
    assert int(out['n_clipped_x']) == 2
    assert weight_diagnostics({}) == {}
    print(f'Global weight ESS and post-clipping selection passed on {len(devices)} CPU device(s)')


if __name__ == '__main__':
    main()
