"""Small independent checks of snapshot ordering and spin normalization."""
import sys
import tempfile
import unittest
from pathlib import Path

import netket as nk
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from fig2_spin_samples import analyze_snapshot, minimal_displacements, momentum_path, plot_results


class SpinSnapshotTest(unittest.TestCase):
    def test_correlations_and_structure(self):
        L, n = 4, 16
        rng = np.random.default_rng(47)
        samples = rng.integers(0, 2, size=(37, 4*n), dtype=np.int8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.npz"
            np.savez(path, samples=samples, beta=1.5)
            factor4 = analyze_snapshot(path, L, "factor4")
            unscaled = analyze_snapshot(path, L, "unscaled")
        self.assertEqual(factor4["beta"], 1.5)
        np.testing.assert_array_equal(factor4["correlations"], unscaled["correlations"])
        np.testing.assert_allclose(factor4["structure"], 4 * unscaled["structure"], atol=1e-14)
        spins = (samples[:, :n].astype(float) - samples[:, n:2*n]) / 2
        positions = np.rint(nk.graph.Grid((L, L), pbc=True).positions).astype(int)
        phase = (-1.0) ** positions.sum(axis=1)
        staggered = spins @ phase
        expected = np.var(staggered) / n
        iq = np.flatnonzero(np.all(unscaled["q_indices"] == [L//2, L//2], axis=1))[0]
        self.assertAlmostEqual(unscaled["structure"][iq], expected, places=13)
        d = minimal_displacements(positions, L)
        nearest = np.array([1, 0])
        ij = np.argwhere(np.all(d == nearest, axis=-1))
        brute = np.mean([np.mean(spins[:, i] * spins[:, j]) - spins[:, i].mean() * spins[:, j].mean()
                         for i, j in ij])
        idx = np.flatnonzero(np.all(unscaled["vectors"] == nearest, axis=1))[0]
        self.assertAlmostEqual(unscaled["correlations"][idx], brute, places=13)
        path, x, ticks = momentum_path(L)
        np.testing.assert_array_equal(path[[0, 2, 4, -1]], [[0, 0], [2, 0], [2, 2], [0, 0]])
        np.testing.assert_allclose(x[[0, 2, 4, -1]], ticks)

    def test_invalid_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.npz"
            np.savez(path, samples=np.zeros((2, 4)), beta=0.)
            with self.assertRaisesRegex(ValueError, "expected nonempty samples"):
                analyze_snapshot(path, 4, "factor4")

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'fig2b_correlations.pdf'
            output.write_bytes(b'existing')
            with self.assertRaises(FileExistsError):
                plot_results([{}], 4, Path(tmp), 'factor4')
            self.assertEqual(output.read_bytes(), b'existing')


if __name__ == "__main__":
    unittest.main()
