"""Test radial reaggregation of the 2B data and the standalone plot."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from plot_fig2c import derive


class Figure2CTest(unittest.TestCase):
    def test_weighted_radial_means_match_explicit_ordered_pairs(self):
        source = ROOT / 'data' / 'fig2b' / 'correlations.csv'
        derived = derive(source)
        self.assertEqual(len(derived), 56)
        with source.open(newline='') as f:
            rows = list(csv.DictReader(f))
        positions = np.array([(x, y) for x in range(8) for y in range(8)])
        difference = positions[:, None, :] - positions[None, :, :]
        wrapped = difference % 8
        displacement = wrapped - 8 * ((wrapped > 4) | ((wrapped == 4) & (difference > 0)))
        for beta in (.5, 1., 2., 3.):
            group = [r for r in rows if np.isclose(float(r['beta']), beta, atol=1e-10, rtol=0)]
            lookup = {(int(r['dx']), int(r['dy'])): float(r['connected_correlation']) for r in group}
            accum = {}
            for d in displacement.reshape(-1, 2):
                if not np.any(d):
                    continue
                radius = float(np.float32(np.linalg.norm(d)))
                accum.setdefault(radius, []).append(lookup[tuple(d)])
            actual = [(r, c) for b, r, c in derived if np.isclose(b, beta, atol=1e-10, rtol=0)]
            self.assertEqual(len(actual), 14)
            for radius, value in actual:
                self.assertAlmostEqual(value, np.mean(accum[radius]), places=14)

    def test_standalone_plot_and_derivation(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'fig2c.png'; csv_out = Path(folder) / 'radial.csv'
            env = dict(os.environ, MPLBACKEND='Agg')
            subprocess.run([sys.executable, str(ROOT / 'analysis' / 'plot_fig2c.py'), '--export-data', str(csv_out)],
                           check=True, capture_output=True, env=env)
            with csv_out.open(newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 56)
            cmd = [sys.executable, str(ROOT / 'analysis' / 'plot_fig2c.py'), str(target)]
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            self.assertTrue(target.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
