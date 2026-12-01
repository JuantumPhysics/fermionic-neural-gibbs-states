"""Check that new-run logs export to the packaged figure-table schema."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'analysis' / 'export_figure_data.py'


class FigureExportTest(unittest.TestCase):
    def test_spinless_fig1b_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / 'run'
            run.mkdir()
            (run / 'config.yaml').write_text(yaml.safe_dump({
                'Lx': 4, 'Ly': 4, 'spinless': True, 'n_per_spin': 7,
                'thermal': {'Vt': 6.5}}))
            for name in ('tevo.log', 'tevo_part2.log'):
                (run / name).write_text(json.dumps({'ham_t': {
                    'Mean': {'real': {'iters': [0.1], 'value': [-1.0]}},
                    'Sigma': {'iters': [0.1], 'value': [0.2]}}}))
            out = Path(folder) / 'nqs.csv'
            subprocess.run([sys.executable, str(SCRIPT), str(run), str(out),
                            '--figure', '1b'], check=True, capture_output=True)
            with out.open(newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ['stage', 'beta', 'energy', 'sigma'])
                self.assertEqual([r['stage'] for r in reader], ['work', 'cooling'])

    def test_new_spinful_run_and_append(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            run = folder / 'new_run'
            run.mkdir()
            config = {'Lx': 4, 'Ly': 4, 'spinless': False, 'n_per_spin': 7,
                      'exp_name': 'new_run', 'thermal': {'Vt': 4.0, 'beta': .2}}
            (run / 'config.yaml').write_text(yaml.safe_dump(config))
            for filename, t in [('tevo.log', .05), ('tevo_part2.log', .1)]:
                log = {'ham_t': {'Mean': {'real': {'iters': [t], 'value': [-3.0]}},
                                 'Sigma': {'iters': [t], 'value': [.2]}}}
                (run / filename).write_text(json.dumps(log))
            output = folder / 'nqs.csv'
            command = [sys.executable, str(SCRIPT), str(run), str(output), '--figure', '1c']
            subprocess.run(command, check=True, capture_output=True)
            with output.open(newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ['U', 'run', 'stage', 'beta', 'energy', 'sigma'])
                rows = list(reader)
            self.assertEqual([r['stage'] for r in rows], ['work', 'cooling'])
            self.assertEqual([r['U'] for r in rows], ['4', '4'])
            self.assertEqual([float(r['beta']) for r in rows], [.1, .2])
            self.assertEqual([float(r['energy']) for r in rows], [-3., -3.])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            merged = folder / 'merged.csv'
            subprocess.run(command[:3] + [str(merged), '--figure', '1c', '--base-table',
                           str(ROOT / 'data/fig1c/nqs.csv')], check=True, capture_output=True)
            with merged.open(newline='') as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(sum(r['run'] == 'new_run' for r in records), 2)


if __name__ == '__main__':
    unittest.main()
