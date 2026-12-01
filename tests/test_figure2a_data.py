"""Checks for bundled Fig. 2A trajectories and plotting."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def rows(folder, name):
    with (folder / name).open(newline='') as f:
        return list(csv.DictReader(f))


class Figure2ATest(unittest.TestCase):
    def test_packaged_curves(self):
        folder = ROOT / 'data' / 'fig2a'
        meta = json.loads((folder / 'metadata.json').read_text())
        self.assertEqual(meta['beta_max'], 3)
        nqs = rows(folder, 'nqs.csv'); dqmc = rows(folder, 'dqmc.csv')
        for u, n, work, cooling, reference in ((2,26,22,282,50), (2,28,22,282,50), (4,26,42,281,40), (6.5,26,42,281,27)):
            runs = [r for r in nqs if float(r['U']) == u and int(r['n_per_spin']) == n]
            self.assertEqual(sum(r['stage'] == 'work' for r in runs), work)
            self.assertEqual(sum(r['stage'] == 'cooling' for r in runs), cooling)
            points = [r for r in dqmc if float(r['U']) == u and int(r['n_per_spin']) == n]
            self.assertEqual(len(points), reference)
            self.assertLessEqual(float(points[-2]['beta']), 3)
            self.assertGreater(float(points[-1]['beta']), 3)
        u2n26 = [r for r in dqmc if float(r['U']) == 2 and int(r['n_per_spin']) == 26 and float(r['beta']) == 1.]
        self.assertEqual(len(u2n26), 3)
        self.assertAlmostEqual(float(u2n26[0]['energy']), -60.7955648)
        self.assertEqual(len({r['source'] for r in u2n26}), 3)
        self.assertTrue(all(float(r['beta']) <= 3 + 1e-12 for r in nqs))

    def test_standalone_plot_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'fig2a.png'
            cmd = [sys.executable, str(ROOT / 'analysis' / 'plot_fig2a.py'), str(target)]
            env = dict(os.environ, MPLBACKEND='Agg')
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            self.assertTrue(target.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
