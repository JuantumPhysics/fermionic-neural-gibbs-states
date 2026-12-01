"""Test old and nested NQS ground-state log conversion without deleting input."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'analysis' / 'export_groundstate.py'


class GroundStateExportTest(unittest.TestCase):
    def run_export(self, obj, *extra):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        folder = Path(folder.name)
        log, csvpath = folder / 'gs_doubled.log', folder / 'gs.csv'
        source = json.dumps({'Energy': obj})
        log.write_text(source)
        result = subprocess.run([sys.executable, str(SCRIPT), str(log), str(csvpath), *extra],
                                capture_output=True, text=True)
        self.assertEqual(log.read_text(), source)
        return result, csvpath

    def test_nested_components(self):
        axis = [0, 1]
        data = {'Mean': {'real': {'iters': axis, 'value': [-1., -2.]},
                         'imag': {'iters': axis, 'value': [0.1, -0.1]}},
                'Sigma': {'iters': axis, 'value': [0.3, 0.2]}}
        result, path = self.run_export(data)
        self.assertEqual(result.returncode, 0, result.stderr)
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[1], {'iteration': '1', 'energy_real': '-2.0',
                                   'energy_imag': '-0.1', 'sigma': '0.2'})

    def test_observable_level_axes_and_missing_statistics(self):
        result, path = self.run_export({'iters': [3], 'Mean': {'real': [-1.]}})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(path.read_text().splitlines()[1], '3,-1.0,,')

    def test_mismatched_component_axis_is_rejected(self):
        result, path = self.run_export({'Mean': {'real': {'iters': [1], 'value': [-1.]}},
                                        'Sigma': {'iters': [2], 'value': [0.1]}})
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(path.exists())

    def test_identical_restart_iterations_are_preserved(self):
        result, path = self.run_export({'iters': [1, 1], 'Mean': {'real': [-1., -1.]}})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('preserved', result.stderr)
        self.assertEqual(len(path.read_text().splitlines()), 3)


if __name__ == '__main__':
    unittest.main()
