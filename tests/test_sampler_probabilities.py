"""Validate the physical/auxiliary exchange proposal probabilities."""
import unittest
import numpy as np
from src.sampler_probabilities import doubled_exchange_probabilities, validate_pa_swap_scope


class DoubledProbabilitiesTest(unittest.TestCase):
    def test_historical_valid_values(self):
        np.testing.assert_allclose(doubled_exchange_probabilities(.2), [.79, .2, .01])
        np.testing.assert_allclose(doubled_exchange_probabilities(0), [.99, 0, .01])
        np.testing.assert_allclose(doubled_exchange_probabilities(.99), [0, .99, .01], atol=1e-15)

    def test_invalid_values_rejected(self):
        for value in (-.01, .995, 1., float('nan')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'thermal.diag_prob'):
                doubled_exchange_probabilities(value)

    def test_optional_swap(self):
        np.testing.assert_allclose(doubled_exchange_probabilities(.2, 0), [.8, .2, 0])
        np.testing.assert_allclose(doubled_exchange_probabilities(.2, .01), [.79, .2, .01])
        for swap in (-.01, 1.01, float('nan')):
            with self.subTest(swap=swap), self.assertRaisesRegex(ValueError, 'pa_swap_prob'):
                doubled_exchange_probabilities(.2, swap)
        with self.assertRaisesRegex(ValueError, 'diag_prob'):
            doubled_exchange_probabilities(.8, .3)

    def test_override_scope(self):
        validate_pa_swap_scope(0.01, False, 8, 8, .2)
        validate_pa_swap_scope(0, True, 4, 4, .2)
        for spinless, lx, ly, diagonal in [(False,4,4,.2), (True,8,8,.2), (True,4,4,None)]:
            with self.subTest(spinless=spinless, lx=lx, ly=ly, diagonal=diagonal):
                with self.assertRaisesRegex(ValueError, 'spinless L=4x4'):
                    validate_pa_swap_scope(0, spinless, lx, ly, diagonal)


if __name__ == '__main__':
    unittest.main()
