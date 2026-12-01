#!/usr/bin/env python3
"""Independent L=4 spinless target-H check for the Fig. 1A energy comparison.

Construct the fixed-N physical matrix directly with bit strings and fermion
signs, then compare it to the package operator and to logged ED endpoints.
Also check local energies of the doubled physical-operator wrapper. This is
an operator/measurement check, not a thermal trajectory or sampler test.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import jax
jax.config.update('jax_enable_x64', True)
import netket as nk
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, expm_multiply

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.operator import FermiHubbardJax, ThermofieldDoubledOperatorJax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thermal', action='store_true', help='also perform the slower, stochastic finite-beta trace check')
    args = parser.parse_args()
    graph = nk.graph.Grid((4, 4), pbc=True)
    old_graph = nk.graph.Hypercube(length=4, n_dim=2, pbc=True)
    edges = [tuple(sorted(map(int, edge))) for edge in graph.edges()]
    assert set(edges) == {tuple(sorted(map(int, edge))) for edge in old_graph.edges()}
    hilbert = nk.hilbert.SpinOrbitalFermions(16, n_fermions=8)
    states = np.asarray(hilbert.all_states(), dtype=np.int8)
    masks = np.sum(states * (1 << np.arange(16, dtype=np.int64)), axis=1, dtype=np.int64)
    lookup = {int(mask): i for i, mask in enumerate(masks)}
    rows, columns, values = [], [], []
    for index, raw_mask in enumerate(masks):
        mask = int(raw_mask)
        diagonal = 0
        for a, b in edges:
            na, nb = (mask >> a) & 1, (mask >> b) & 1
            diagonal += na * nb
            if na != nb:
                between = ((1 << b) - 1) ^ ((1 << (a + 1)) - 1)
                parity = (mask & between).bit_count() % 2
                rows.append(lookup[mask ^ (1 << a) ^ (1 << b)])
                columns.append(index)
                values.append(-1 if parity == 0 else 1)
        rows.append(index)
        columns.append(index)
        values.append(diagonal)
    independent = coo_matrix((values, (rows, columns)), shape=(len(states), len(states))).tocsr()
    operator = FermiHubbardJax(hilbert, graph, t=1, V=1, U=None)
    current = operator.to_sparse().tocsr()
    diff = independent - current
    max_diff = np.max(np.abs(diff.data)) if diff.nnz else 0.
    assert max_diff < 1e-12, max_diff

    # At infinite temperature each bond has P(occupied,occupied)=N(N-1)/M(M-1).
    infinite_temp = independent.diagonal().mean()
    assert np.isclose(infinite_temp, 32 * 8 * 7 / (16 * 15), atol=1e-12)
    ground = eigsh(independent, k=1, which='SA', return_eigenvectors=False, tol=1e-10)[0]
    metadata = json.loads((ROOT / 'data/fig1a/metadata.json').read_text())
    recorded_ground = metadata['ground_state_energy']
    assert np.isclose(ground, recorded_ground, atol=1e-10, rtol=0)

    # Local energies of H ⊗ 1 for a smooth complex test amplitude, without
    # constructing the huge doubled matrix. The comparison uses independent
    # physical sparse rows and verifies that auxiliary occupations stay fixed.
    doubled = ThermofieldDoubledOperatorJax(operator)
    rng = np.random.default_rng(817)
    sample_indices = rng.choice(len(states), size=16, replace=False)
    aux_indices = rng.choice(len(states), size=16, replace=False)
    physical, auxiliary = states[sample_indices], states[aux_indices]
    inputs = np.concatenate((physical, auxiliary), axis=1)
    connected, matrix_elements = doubled.get_conn_padded(inputs)
    connected, matrix_elements = np.asarray(connected), np.asarray(matrix_elements)
    real_weights = np.linspace(-.2, .2, 32)
    imag_weights = np.linspace(.1, -.1, 32)
    def psi(x):
        coupled = np.sum(x[..., :16] * x[..., 16:], axis=-1)
        return np.exp(.02 * (x @ real_weights) + .03j * (x @ imag_weights) + .01j * coupled)
    actual = np.sum(matrix_elements * psi(connected) / psi(inputs)[:, None], axis=1)
    expected = []
    for physical_index, aux, config in zip(sample_indices, auxiliary, inputs):
        row = independent.getrow(physical_index)
        paired = np.concatenate((states[row.indices], np.broadcast_to(aux, (row.nnz, 16))), axis=1)
        expected.append(np.sum(row.data * psi(paired) / psi(config)))
    err = np.max(np.abs(actual - np.asarray(expected)))
    assert err < 1e-10, err
    print(f'{len(states)} physical states, {len(edges)} bonds: full physical sparse matrix max difference {max_diff:g}')
    print(f'infinite-temperature energy {infinite_temp:.15g}; independent ground {ground:.15g}, saved {recorded_ground:.15g}')
    print(f'16 doubled-operator complex local energies: max absolute difference {err:.3g}')

    if args.thermal:
        # This stochastic trace estimate is a sanity check, not exact ED.
        # Each Rademacher vector independently estimates both thermal traces;
        # the ratio has finite-sample bias and the delta-method error is only
        # an estimate of vector-sampling uncertainty.
        rng = np.random.default_rng(912)
        vectors = rng.choice([-1., 1.], size=(len(states), 64))
        with (ROOT / 'data/fig1a/exact.csv').open(newline='') as stream:
            recorded = list(csv.DictReader(stream))
        reference_beta = np.array([float(row['beta']) for row in recorded])
        reference_energy = np.array([float(row['energy']) for row in recorded])
        for beta in (1., 1.1):
            operator_beta = (-beta / 2) * independent
            evolved = expm_multiply(operator_beta, vectors, traceA=(-beta / 2) * independent.diagonal().sum())
            norms = np.sum(evolved * evolved, axis=0)
            numerators = np.sum(evolved * (independent @ evolved), axis=0)
            estimate = numerators.sum() / norms.sum()
            error = np.std((numerators - estimate * norms) / norms.mean(), ddof=1) / np.sqrt(len(norms))
            saved = np.interp(beta, reference_beta, reference_energy)
            assert abs(estimate - saved) < max(.25, 5 * error), (estimate, saved, error)
            print(f'β={beta:g}: stochastic trace {estimate:.6f} ± {error:.6f}; '
                  f'linearly interpolated saved curve {saved:.6f}')


if __name__ == '__main__':
    main()
