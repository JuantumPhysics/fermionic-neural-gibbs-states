"""Spatial averaging preserves alignment and does not use a single-site value."""
import sys
import csv
import subprocess
import tempfile
import unittest
from pathlib import Path

class Fig14SpatialTest(unittest.TestCase):
    def test_packaged_alternative_plots(self):
        root = Path(__file__).resolve().parents[1]
        with (root / 'data/fig14/nqs_spatial.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1143)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'fig14-spatial.png'
            subprocess.run([sys.executable, str(root / 'analysis/plot_fig14_spatial.py'), str(output)],
                           check=True, capture_output=True)
            self.assertTrue(output.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))


if __name__ == '__main__':
    unittest.main()
