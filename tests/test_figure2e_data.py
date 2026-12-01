"""Check Fig. 2E's momentum path and standalone plot."""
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
from plot_fig2e import derive, path_points


class Figure2ETest(unittest.TestCase):
    def test_path_and_normalization(self):
        source = ROOT / 'data' / 'fig2d' / 'structure_factor.csv'
        factor4 = derive(source, 'factor4')
        unscaled = derive(source, 'unscaled')
        self.assertEqual(len(factor4), 52)
        indices, distance = path_points()
        self.assertEqual([indices[i] for i in (0,4,8,12)], [(0,0),(4,0),(4,4),(0,0)])
        np.testing.assert_allclose(distance[[0,4,8,12]], [0,np.pi,2*np.pi,2*np.pi+np.sqrt(2)*np.pi])
        for old, new in zip(factor4, unscaled):
            self.assertEqual(old[:4], new[:4])
            self.assertEqual(new[4], old[4]/4)

    def test_standalone_both_normalizations_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, MPLBACKEND='Agg')
            target = Path(folder) / 'path.csv'
            subprocess.run([sys.executable, str(ROOT / 'analysis' / 'plot_fig2e.py'), '--export-data', str(target)],
                           check=True, capture_output=True, env=env)
            with target.open(newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 52)
            for choice in ('factor4', 'unscaled'):
                out = Path(folder) / f'{choice}.png'
                cmd = [sys.executable, str(ROOT / 'analysis' / 'plot_fig2e.py'), str(out), '--normalization', choice]
                subprocess.run(cmd, check=True, capture_output=True, env=env)
                self.assertTrue(out.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
                self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
