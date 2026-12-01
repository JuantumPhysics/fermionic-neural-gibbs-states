"""Taylor-root expansions retain their mathematical order and reject invalid inputs."""
import math
import unittest
import numpy as np

from fidelity.src.propagator.tre import TREGenerator


class TaylorRootOrderTests(unittest.TestCase):
    def test_all_supported_orders_expand_to_taylor_polynomial(self):
        for order in range(5):
            with self.subTest(order=order):
                generator = TREGenerator(None, lambda _: None, order=order)
                polynomial = np.array([1.+0.j])
                for root in generator.coeffs:
                    polynomial = np.convolve(polynomial, [1., -root])
                expected = [(-1)**k / math.factorial(k) for k in range(order+1)]
                np.testing.assert_allclose(polynomial, expected, atol=1e-14)

    def test_invalid_orders_raise_clear_value_error(self):
        for order in (-1, 5, 3.5, True):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, 'order'):
                TREGenerator(None, lambda _: None, order=order)


if __name__ == '__main__':
    unittest.main()
