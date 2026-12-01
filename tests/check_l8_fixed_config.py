#!/usr/bin/env python3
"""Fixed-configuration L8 model/operator wiring check; no MC sampling.

This only evaluates a few predetermined valid configurations. It does not
optimize a state, check its thermal accuracy, or establish GPU performance.
"""
import argparse
import time

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np

from src.models.finiteT import TFDStateLastOptimizedV3
from src.operator import FermiHubbardJax, ThermofieldDoubledOperatorJax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edge', choices=('on', 'off'), default='on')
    args = parser.parse_args()
    started = time.monotonic()
    graph = nk.graph.Grid((8, 8), pbc=True)
    hi = nk.hilbert.SpinOrbitalFermions(64, s=.5, n_fermions_per_spin=(26, 26))
    hid = nk.hilbert.DoubledHilbert(hi)
    model = TFDStateLastOptimizedV3(
        hi, graph, n_layers=2, hidden_dim=24, n_heads=6,
        output_dim_orbs=24, n_layers_orbs=1, small_det=True, n_det=1,
        use_vit=True, use_bf=True, use_j=True, use_qk=False, new_jast=True,
        use_edge_int=(args.edge == 'on'), pair_matrix_init=jax.nn.initializers.zeros,
        prefac_init=jax.nn.initializers.constant(.05), param_dtype=jnp.float64,
        include_pos=True)
    # Seeded fixtures are explicit, not Markov samples or a simulation run.
    rng = np.random.default_rng(11)
    configs = np.zeros((2, 256), dtype=np.int8)
    for c in configs:
        for start in (0, 64, 128, 192):
            c[start + rng.choice(64, 26, replace=False)] = 1
    inputs = jnp.asarray(configs)
    variables = model.init(jax.random.PRNGKey(123), inputs)
    values = model.apply(variables, inputs)
    values = np.asarray(jax.block_until_ready(values))
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise AssertionError(f'bad model log amplitudes: {values}')
    physical = FermiHubbardJax(hi, graph, t=1, U=6.5, V=None)
    free = FermiHubbardJax(hi, graph, t=1, U=0, V=None)
    work = ThermofieldDoubledOperatorJax(physical, op_tf=free, coeff_tf=1)
    connected, elements = work.get_conn_padded(inputs)
    connected, elements = np.asarray(connected), np.asarray(elements)
    if connected.shape[:2] != elements.shape or connected.shape[0] != 2 or connected.shape[-1] != hid.size:
        raise AssertionError((connected.shape, elements.shape, hid.size))
    if not np.all(np.isfinite(elements)):
        raise AssertionError('nonfinite operator elements')
    for sample, xs, ms in zip(configs, connected, elements):
        valid = xs[np.asarray(ms) != 0]
        for start in (0, 64, 128, 192):
            if not np.all(valid[:, start:start+64].sum(axis=1) == 26):
                raise AssertionError('operator left fixed spin-particle sector')
        diagonal = ms[np.all(xs == sample, axis=1)].sum()
        physical_doubles = np.count_nonzero(sample[:64] * sample[64:128])
        if not np.isclose(diagonal, 6.5 * physical_doubles):
            raise AssertionError((diagonal, 6.5*physical_doubles))
    count = sum(x.size for x in jax.tree.leaves(variables['params']))
    print(f'L8 fixed fixtures: 2 configurations, 4 subsectors x 26 particles, '
          f'edge={args.edge}, parameters={count}, output shape={values.shape}')
    print(f'work connections shape={connected.shape}; spin sectors and U*n_up*n_down diagonal checked')
    print(f'elapsed={time.monotonic()-started:.2f}s; no sampling, evolution, or GPU validation')


if __name__ == '__main__':
    main()
