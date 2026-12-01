"""Checks for the bundled Fig. 1B plotting inputs and standalone plot."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Figure1BTest(unittest.TestCase):
    def test_packaged_series(self):
        folder = ROOT / 'data' / 'fig1b'
        meta = json.loads((folder / 'metadata.json').read_text())
        self.assertEqual(meta['historical_e_infinity_line'], 36.4)
        self.assertAlmostEqual(meta['consistently_shifted_e_infinity'], 38.39316021073253)
        with (folder / 'nqs.csv').open(newline='') as f:
            nqs = list(csv.DictReader(f))
        self.assertEqual(sum(r['stage'] == 'work' for r in nqs), 22)
        self.assertEqual(sum(r['stage'] == 'cooling' for r in nqs), 182)
        self.assertTrue(all(float(r['beta']) <= 2 + 1e-12 for r in nqs))
        with (folder / 'tpq.csv').open(newline='') as f:
            tpq = list(csv.DictReader(f))
        self.assertEqual(len(tpq), 102)
        self.assertTrue(all(int(r['n_samples']) == 1024 for r in tpq))
        row = next(r for r in tpq if float(r['beta']) == .5)
        self.assertAlmostEqual(float(row['energy']), -1.5576721962, places=9)
        self.assertAlmostEqual(float(row['weighted_sample_spread']), .0945016969, places=9)
        with (folder / 'exact.csv').open(newline='') as f:
            exact = list(csv.DictReader(f))
        self.assertEqual(len(exact), 41)
        self.assertLessEqual(float(exact[-2]['beta']), 2)
        self.assertGreater(float(exact[-1]['beta']), 2)

    def test_standalone_plot_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'fig1b.png'
            cmd = [sys.executable, str(ROOT / 'analysis' / 'plot_fig1b.py'), str(target)]
            env = dict(os.environ, MPLBACKEND='Agg')
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            self.assertTrue(target.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)
            shifted = Path(folder) / 'shifted.png'
            subprocess.run([sys.executable, str(ROOT / 'analysis' / 'plot_fig1b.py'),
                            str(shifted), '--shift-infinity'], check=True, capture_output=True, env=env)
            self.assertTrue(shifted.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(target.read_bytes(), shifted.read_bytes())


if __name__ == '__main__':
    unittest.main()
