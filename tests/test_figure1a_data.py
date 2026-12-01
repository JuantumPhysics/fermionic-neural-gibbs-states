"""Validate Fig. 1A's packaged data and standalone plotting path."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Fig1ADataTest(unittest.TestCase):
    def test_data_layout_and_series(self):
        data = ROOT / 'data' / 'fig1a'
        meta = json.loads((data / 'metadata.json').read_text())
        self.assertAlmostEqual(meta['ground_state_energy'], -7.229497409139551)
        with (data / 'nqs.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        counts = {(beta, stage): sum(float(r['beta0']) == beta and r['stage'] == stage for r in rows)
                  for beta in (.25, .5, 1.) for stage in ('work', 'cooling')}
        self.assertEqual(counts, {(.25, 'work'): 26, (.25, 'cooling'): 176,
                                  (.5, 'work'): 51, (.5, 'cooling'): 151,
                                  (1., 'work'): 101, (1., 'cooling'): 101})
        self.assertTrue(all(float(r['beta']) <= 2 + 1e-12 for r in rows))
        with (data / 'exact.csv').open(newline='') as f:
            exact = list(csv.DictReader(f))
        self.assertEqual(len(exact), 41)
        self.assertGreater(float(exact[-1]['beta']), 2.)
        self.assertLessEqual(float(exact[-2]['beta']), 2.)

    def test_plot_with_packaged_data(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'fig1a.png'
            cmd = [sys.executable, str(ROOT / 'analysis' / 'plot_fig1a.py'), str(output)]
            subprocess.run(cmd, check=True, env=dict(os.environ, MPLBACKEND='Agg'), capture_output=True)
            self.assertTrue(output.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            result = subprocess.run(cmd, env=dict(os.environ, MPLBACKEND='Agg'), capture_output=True)
            self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
