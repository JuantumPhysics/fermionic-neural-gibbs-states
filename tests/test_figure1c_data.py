"""Checks for bundled Fig. 1C values and plotting."""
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


class Figure1CTest(unittest.TestCase):
    def test_packaged_curves(self):
        folder = ROOT / 'data' / 'fig1c'
        metadata = json.loads((folder / 'metadata.json').read_text())
        self.assertEqual(metadata['beta_max'], 4)
        nqs = rows(folder, 'nqs.csv'); tpq = rows(folder, 'tpq.csv'); gs = rows(folder, 'ground_state.csv')
        for u in (1, 2, 4):
            self.assertEqual(sum(int(r['U']) == u and r['stage'] == 'work' for r in nqs), 21)
            self.assertEqual(sum(int(r['U']) == u and r['stage'] == 'cooling' for r in nqs), 381)
            points = [r for r in tpq if int(r['U']) == u]
            self.assertEqual(len(points), 22)
            self.assertLessEqual(float(points[-2]['beta']), 4)
            self.assertGreater(float(points[-1]['beta']), 4)
            state = next(r for r in gs if int(r['U']) == u)
            self.assertEqual((state['kx'], state['ky'], state['scan_kblocks']), ('0', '0', '0'))
        self.assertTrue(all(float(r['beta']) <= 4 + 1e-12 for r in nqs))

    def test_standalone_plot_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'fig1c.png'
            cmd = [sys.executable, str(ROOT / 'analysis' / 'plot_fig1c.py'), str(target)]
            env = dict(os.environ, MPLBACKEND='Agg')
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            self.assertTrue(target.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
