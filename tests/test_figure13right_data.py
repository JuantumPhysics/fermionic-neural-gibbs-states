"""Test the relative excitation-energy bias panel and denominator guards."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from plot_fig13right import derive, relative_bias


class Figure13RightTest(unittest.TestCase):
    def test_ratio_and_zero_denominator(self):
        rows = derive(ROOT/'data'/'fig1c', ROOT/'data'/'fig13left')
        self.assertEqual(len(rows), 1143)
        for u in (1,2,4):
            group = [r for r in rows if r[0] == u]
            self.assertEqual(len(group), 381)
            for _, beta, en, et, e0, ratio in group:
                self.assertEqual(ratio, (en-et)/(et-e0))
        with self.assertRaisesRegex(ValueError, 'undefined'):
            relative_bias(-1., -2., -2.)
        with self.assertRaisesRegex(ValueError, 'finite'):
            relative_bias(float('nan'), -2., -3.)
        self.assertGreater(relative_bias(1., 0., -1e-12), 1e11)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, MPLBACKEND='Agg')
            out = Path(folder) / 'right.csv'
            subprocess.run([sys.executable, str(ROOT/'analysis'/'plot_fig13right.py'), '--export-data', str(out)],
                           check=True, capture_output=True, env=env)
            with out.open(newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1143)
            image = Path(folder) / 'right.png'
            cmd = [sys.executable, str(ROOT/'analysis'/'plot_fig13right.py'), str(image)]
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
