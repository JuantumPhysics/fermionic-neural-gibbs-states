"""Test deterministic reference bootstrap without a QuSpin installation."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    "tpq_bootstrap", Path(__file__).resolve().parents[1] / "tpq" / "bootstrap.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class BootstrapTest(unittest.TestCase):
    def test_shared_seed_replays_several_observables(self):
        z = np.array([[1., 2.], [2., 1.], [3., 4.], [4., 3.]])
        a = np.array([[1., 4.], [3., 7.], [5., 2.], [8., 1.]])
        b = a * a

        def run(seed):
            rng = np.random.default_rng(seed)
            return [module.bootstrap_mean(x, z, n_bootstrap=50, rng=rng)
                    for x in (a, b)]

        first, second, different = run(27), run(27), run(28)
        for (mean, error), (replayed_mean, replayed_error), x in zip(first, second, (a, b)):
            np.testing.assert_array_equal(mean, replayed_mean)
            np.testing.assert_array_equal(error, replayed_error)
            np.testing.assert_allclose(mean, x.mean(axis=0) / z.mean(axis=0))
        self.assertFalse(np.array_equal(first[0][1], different[0][1]))


if __name__ == "__main__":
    unittest.main()
