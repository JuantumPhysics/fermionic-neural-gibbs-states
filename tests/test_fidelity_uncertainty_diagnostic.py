"""Deterministic checks for the optional two-sample uncertainty diagnostic."""
import unittest
import numpy as np
from analysis.fidelity_uncertainty_diagnostic import two_sample_fidelity_uncertainty


class FidelityErrorDiagnosticTest(unittest.TestCase):
    def test_constant_overlaps_zero_error_even_with_unequal_weights(self):
        x = np.full((16, 128), 2+1j)
        y = np.full((16, 128), .3-.2j)
        wx = np.arange(x.size).reshape(x.shape)+1
        wy = np.arange(y.size, 0, -1).reshape(y.shape)
        result = two_sample_fidelity_uncertainty(x, wx, y, wy, block_x=16, block_y=16)
        self.assertAlmostEqual(result['infidelity'], 1-np.real((2+1j)*(.3-.2j)))
        self.assertLess(result['error_combined'], 1e-14)

    def test_error_conditions(self):
        a = np.ones((16, 128))
        with self.assertRaises(ValueError):
            two_sample_fidelity_uncertainty(a, -a, a, a)
        with self.assertRaises(ValueError):
            two_sample_fidelity_uncertainty(a, a, a, a, block_x=3)
        with self.assertRaises(ValueError):
            two_sample_fidelity_uncertainty(a, np.zeros_like(a), a, a)
        with self.assertRaises(ValueError):
            two_sample_fidelity_uncertainty(a.ravel(), a.ravel(), a, a)


if __name__ == '__main__':
    unittest.main()
