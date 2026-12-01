"""Test the Fig. 13 center energy-difference panel."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from plot_fig13center import derive


class Figure13CenterTest(unittest.TestCase):
    def test_energy_difference(self):
        rows = derive(ROOT/'data'/'fig1c', ROOT/'data'/'fig13left')
        self.assertEqual(len(rows), 1143)
        for u in (1,2,4):
            group = [r for r in rows if r[0] == u]
            self.assertEqual(len(group), 381)
            for _, beta, en, et, difference in group:
                self.assertEqual(difference, (en-et)/16)
        final_u4 = [r for r in rows if r[0] == 4][-1]
        self.assertAlmostEqual(final_u4[4], .011390440036496696, places=13)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, MPLBACKEND='Agg')
            out = Path(folder) / 'center.csv'
            subprocess.run([sys.executable, str(ROOT/'analysis'/'plot_fig13center.py'), '--export-data', str(out)],
                           check=True, capture_output=True, env=env)
            with out.open(newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1143)
            image = Path(folder) / 'center.png'
            cmd = [sys.executable, str(ROOT/'analysis'/'plot_fig13center.py'), str(image)]
            subprocess.run(cmd, check=True, capture_output=True, env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)


if __name__ == '__main__':
    unittest.main()
