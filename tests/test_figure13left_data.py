"""Validate the combined-uncertainty Figure 13 left panel."""
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from plot_fig13left import derive


class Figure13LeftTest(unittest.TestCase):
    def test_full_knots_and_combined_uncertainty(self):
        supplement = ROOT / 'data' / 'fig13left'
        with (supplement / 'tpq_supplement.csv').open(newline='') as f:
            knots = list(csv.DictReader(f))
        for u in (1, 2, 4):
            group = [r for r in knots if int(r['U']) == u]
            self.assertEqual(len(group), 25)
            self.assertEqual([float(r['beta']) for r in group if r['energy_if_not_in_fig1c']], [6.,7.,8.])
        rows = derive(ROOT / 'data' / 'fig1c', supplement)
        self.assertEqual(len(rows), 1143)
        for u in (1,2,4):
            group = [r for r in rows if r[0] == u]
            self.assertEqual(len(group), 381)
            for _, beta, energy, sigma, ref, ref_sigma, z in group:
                self.assertAlmostEqual(z, (energy-ref)/math.hypot(sigma, ref_sigma), places=13)
        u2 = [r for r in rows if r[0] == 2]
        self.assertAlmostEqual(u2[-1][6], 9.682043955612997, places=11)
        self.assertNotAlmostEqual(u2[-1][6], (u2[-1][2]-u2[-1][4])/u2[-1][3], places=5)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, MPLBACKEND='Agg')
            target = Path(folder) / 'fig13left.csv'
            subprocess.run([sys.executable, str(ROOT/'analysis'/'plot_fig13left.py'), '--export-data', str(target)],
                           check=True, capture_output=True, env=env)
            with target.open(newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1143)
            out = Path(folder) / 'figure.png'
            cmd = [sys.executable, str(ROOT/'analysis'/'plot_fig13left.py'), str(out)]
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            self.assertTrue(out.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
