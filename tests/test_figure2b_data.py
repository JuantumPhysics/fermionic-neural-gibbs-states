"""Checks for bundled Fig. 2B correlation data and standalone plot."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Figure2BTest(unittest.TestCase):
    def test_packaged_correlations(self):
        folder = ROOT / 'data' / 'fig2b'
        meta = json.loads((folder / 'metadata.json').read_text())
        self.assertEqual(meta['n_per_spin'], 26)
        self.assertTrue(all(n == 32768 for n in meta['n_samples_by_beta'].values()))
        with (folder / 'correlations.csv').open(newline='') as f:
            values = list(csv.DictReader(f))
        self.assertEqual(len(values), 320)
        for beta in (.5, 1., 2., 3.):
            group = [r for r in values if math.isclose(float(r['beta']), beta, abs_tol=1e-10)]
            self.assertEqual(len(group), 80)
            self.assertEqual(len({(int(r['dx']), int(r['dy'])) for r in group}), 80)
            self.assertFalse(any(int(r['dx']) == int(r['dy']) == 0 for r in group))
            self.assertTrue(all(math.isfinite(float(r['connected_correlation'])) for r in group))

    def test_standalone_plot_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'fig2b.png'
            cmd = [sys.executable, str(ROOT / 'analysis' / 'plot_fig2b.py'), str(target)]
            env = dict(os.environ, MPLBACKEND='Agg')
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            self.assertTrue(target.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
