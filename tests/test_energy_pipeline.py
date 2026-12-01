"""Exercise the actual energy export and plotting command-line tools together."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / 'analysis' / 'export_energy.py'
PLOT = ROOT / 'analysis' / 'plot_energy.py'


class EnergyPipelineTest(unittest.TestCase):
    def test_export_then_plot_nested_complex_and_restart(self):
        # Format and repeated boundary match a real restarted FidelityJsonLog.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log, data, image = (root / 'tevo_part2.log', root / 'energy.csv', root / 'energy.png')
            times = [.01, .015, .015, .02]
            log.write_text(json.dumps({'ham_t': {
                'Mean': {'real': {'iters': times, 'value': [1., .8, .8, .6]},
                         'imag': {'iters': times, 'value': [.01, .02, .02, .03]}},
                'Sigma': {'iters': times, 'value': [.1, .2, .2, .3]}}}))
            original = log.read_bytes()
            subprocess.run([sys.executable, str(EXPORT), str(log), str(data),
                            '--deduplicate-identical'], check=True, capture_output=True)
            with data.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(row['beta']) for row in rows], [.02, .03, .04])
            self.assertEqual([float(row['energy']) for row in rows], [1., .8, .6])
            self.assertEqual([float(row['sigma']) for row in rows], [.1, .2, .3])
            env = dict(os.environ, MPLBACKEND='Agg')
            subprocess.run([sys.executable, str(PLOT), str(data), str(image)],
                           check=True, capture_output=True, env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertEqual(log.read_bytes(), original)

    def test_plot_rejects_input_as_output(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / 'energy.csv'
            data.write_text('beta,energy,sigma\n0.1,-1,0.1\n')
            result = subprocess.run([sys.executable, str(PLOT), str(data), str(data)],
                                    capture_output=True, text=True, env=dict(os.environ, MPLBACKEND='Agg'))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('must not overwrite', result.stderr)
            self.assertEqual(data.read_text(), 'beta,energy,sigma\n0.1,-1,0.1\n')

    def test_plot_accepts_partial_and_nonfinite_uncertainty(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / 'energy.csv'
            image = Path(folder) / 'energy.png'
            data.write_text('beta,energy,sigma\n0.1,-1,0.1\n0.2,-2,\n0.3,-3,nan\n')
            subprocess.run([sys.executable, str(PLOT), str(data), str(image)], check=True,
                           capture_output=True, env=dict(os.environ, MPLBACKEND='Agg'))
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))

    def test_existing_output_needs_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log, data, image = (root / 'tevo_part2.log', root / 'energy.csv', root / 'energy.png')
            log.write_text(json.dumps({'ham_t': {'iters': [.1], 'Mean': {'real': [-1.]}, 'Sigma': [.1]}}))
            data.write_text('previous data')
            result = subprocess.run([sys.executable, str(EXPORT), str(log), str(data)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(data.read_text(), 'previous data')
            subprocess.run([sys.executable, str(EXPORT), str(log), str(data), '--overwrite'], check=True)
            image.write_bytes(b'previous image')
            env = dict(os.environ, MPLBACKEND='Agg')
            result = subprocess.run([sys.executable, str(PLOT), str(data), str(image)], capture_output=True, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(image.read_bytes(), b'previous image')
            subprocess.run([sys.executable, str(PLOT), str(data), str(image), '--overwrite'], check=True, env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))


if __name__ == '__main__':
    unittest.main()
