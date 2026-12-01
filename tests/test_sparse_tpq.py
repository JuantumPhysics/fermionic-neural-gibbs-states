"""Compare sparse, norm-tracked TPQ with a direct spectral calculation."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from tpq.sparse_tpq import sparse_tpq


class SparseTPQTest(unittest.TestCase):
    def test_weights_match_direct_unnormalized_states(self):
        h = np.array([[0.2, 0.35, 0.0], [0.35, 1.1, 0.2], [0.0, 0.2, 3.8]])
        betas = [1.0, 0.0, 0.5, 1.0]
        count, seed = 1024, 117
        result = sparse_tpq(csr_matrix(h), betas, count, seed, 30, 7, batch_size=31)

        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(count, len(h), 2))
        vectors = (raw[..., 0] + 1j * raw[..., 1]).T
        vectors /= np.linalg.norm(vectors, axis=0)
        eig, u = np.linalg.eigh(h)
        probabilities = np.abs(u.conj().T @ vectors)**2
        for beta, row in zip(betas, result):
            boltzmann = np.exp(-beta * eig)[:, None]
            weights = np.sum(boltzmann * probabilities, axis=0)
            numerators = np.sum(eig[:, None] * boltzmann * probabilities, axis=0)
            expected = numerators.sum() / weights.sum()
            np.testing.assert_allclose(row['tpq_energy'], expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(row['weight_ess'], weights.sum()**2 / np.dot(weights, weights),
                                       rtol=1e-12, atol=1e-12)
        repeat = sparse_tpq(csr_matrix(h), betas, count, seed, 30, 7, batch_size=64)
        for a, b in zip(result, repeat):
            np.testing.assert_allclose(a['tpq_energy'], b['tpq_energy'], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a['tpq_bootstrap_stderr'], b['tpq_bootstrap_stderr'],
                                       rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
