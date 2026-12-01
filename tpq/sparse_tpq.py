"""Canonical TPQ estimates from norm-tracked sparse imaginary-time evolution."""

import numpy as np
from scipy.sparse.linalg import expm_multiply


def sparse_tpq(hamiltonian, betas, n_vectors, seed, bootstrap, bootstrap_seed,
               batch_size=16):
    """Evolve normalized vectors while retaining their unnormalized log norms.

    Every step applies exp(-delta_beta H / 2); its squared norm multiplies the
    trajectory's weight. The energy estimate is the ratio of the weighted
    energy sum to the weight sum. Bootstrap resampling is over whole vectors.
    """
    betas = np.asarray(betas, dtype=float)
    if betas.ndim != 1 or not len(betas) or not np.all(np.isfinite(betas)) or np.any(betas < 0):
        raise ValueError('betas must be a nonempty sequence of finite nonnegative values')
    if n_vectors < 2 or bootstrap < 2 or batch_size < 1:
        raise ValueError('n_vectors and bootstrap must be >=2 and batch_size must be positive')
    n_states, n_cols = hamiltonian.shape
    if n_states == 0 or n_states != n_cols:
        raise ValueError('hamiltonian must be a nonempty square matrix')

    energies = np.empty((len(betas), n_vectors), dtype=float)
    log_weights = np.empty_like(energies)
    rng = np.random.default_rng(seed)
    order = np.argsort(betas, kind='stable')
    trace = np.asarray(hamiltonian.diagonal()).sum()
    for start in range(0, n_vectors, batch_size):
        stop = min(start + batch_size, n_vectors)
        raw = rng.normal(size=(stop - start, n_states, 2))
        state = (raw[..., 0] + 1j * raw[..., 1]).T
        state /= np.linalg.norm(state, axis=0)
        log_norm2 = np.zeros(stop - start)
        previous_beta = 0.0
        for index in order:
            delta = betas[index] - previous_beta
            if delta:
                state = expm_multiply((-0.5 * delta) * hamiltonian, state,
                                      traceA=(-0.5 * delta) * trace)
                norm2 = np.sum(np.abs(state)**2, axis=0)
                if not np.all(np.isfinite(norm2)) or np.any(norm2 <= 0):
                    raise FloatingPointError('invalid imaginary-time norm; reduce the beta interval')
                state /= np.sqrt(norm2)
                log_norm2 += np.log(norm2)
            h_state = hamiltonian @ state
            energies[index, start:stop] = np.sum(np.conj(state) * h_state, axis=0).real
            log_weights[index, start:stop] = log_norm2
            previous_beta = betas[index]

    brng = np.random.default_rng(bootstrap_seed)
    picks = brng.integers(0, n_vectors, size=(bootstrap, n_vectors))
    rows = []
    for index, beta in enumerate(betas):
        weights = np.exp(log_weights[index] - np.max(log_weights[index]))
        energy = energies[index]
        estimate = np.dot(weights, energy) / weights.sum()
        boot_weights = weights[picks]
        boot = np.sum(boot_weights * energy[picks], axis=1) / boot_weights.sum(axis=1)
        rows.append({'beta': float(beta), 'exact_energy': None,
                     'tpq_energy': float(estimate),
                     'tpq_bootstrap_stderr': float(np.std(boot, ddof=1)),
                     'weight_ess': float(weights.sum()**2 / np.dot(weights, weights))})
    return rows
