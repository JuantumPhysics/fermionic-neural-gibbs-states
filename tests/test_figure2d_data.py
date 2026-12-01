"""Check Fig. 2D data, normalization options and standalone plots."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from plot_fig2d import read_data


class Figure2DTest(unittest.TestCase):
    def test_normalizations_and_metadata(self):
        folder = ROOT / 'data' / 'fig2d'
        meta = json.loads((folder / 'metadata.json').read_text())
        self.assertTrue(all(n == 32768 for n in meta['n_samples_by_beta'].values()))
        old = read_data(folder / 'structure_factor.csv', 'factor4')
        unscaled = read_data(folder / 'structure_factor.csv', 'unscaled')
        expected = [.7536531867808662, .9608265550341457, 1.1553462007432245, 1.2375650918111205]
        for (beta, k, values), (_, k2, values2), peak in zip(old, unscaled, expected):
            np.testing.assert_array_equal(k, k2)
            np.testing.assert_array_equal(values2, values / 4)
            self.assertAlmostEqual(values[(k[:, 0] == 4) & (k[:, 1] == 4)][0], peak)
            self.assertAlmostEqual(values[(k[:, 0] == 0) & (k[:, 1] == 0)][0], 0., places=12)

    def test_standalone_both_normalizations_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, MPLBACKEND='Agg')
            for choice in ('factor4', 'unscaled'):
                target = Path(folder) / f'{choice}.png'
                cmd = [sys.executable, str(ROOT / 'analysis' / 'plot_fig2d.py'), str(target), '--normalization', choice]
                subprocess.run(cmd, check=True, capture_output=True, env=env)
                self.assertTrue(target.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
                self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
