"""Regression tests for the two observed NetKet energy-log formats."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from analysis.export_energy import read_energy_log, read_energy_run

EXPORTER = Path(__file__).resolve().parents[1] / 'analysis' / 'export_energy.py'


class EnergyExportTest(unittest.TestCase):
    def test_python_interface_reads_native_stages_and_preserves_boundaries(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            work = {'ham_t': {'Mean': {'real': {'iters': [.1, .2], 'value': [-2., -3.]}},
                              'Sigma': {'iters': [.1, .2], 'value': [.2, .3]}}}
            cooling = {'ham_t': {'iters': [.2, .2, .3], 'Mean': {'real': [-3., -3., -4.]},
                                 'Sigma': [.3, .3, .4]}}
            (run / 'tevo.log').write_text(json.dumps(work))
            (run / 'tevo_part2.log').write_text(json.dumps(cooling))
            rows = read_energy_run(run)
            self.assertEqual([r['stage'] for r in rows], ['work', 'work', 'cooling', 'cooling', 'cooling'])
            self.assertEqual([r['time'] for r in rows], [.1, .2, .2, .2, .3])
            self.assertEqual([r['beta'] for r in rows], [.2, .4, .4, .4, .6])
            self.assertEqual([r['energy'] for r in rows], [-2., -3., -3., -3., -4.])
            self.assertEqual([r['sigma'] for r in rows], [.2, .3, .3, .3, .4])
            self.assertEqual(read_energy_log(run / 'tevo.log', stage='work'), rows[:2])
            with self.assertRaisesRegex(ValueError, 'stage must'):
                read_energy_log(run / 'tevo.log', stage='other')

    def test_python_interface_missing_sigma_and_conflicting_axes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'tevo.log'
            path.write_text(json.dumps({'ham_t': {'iters': [.1], 'Mean': {'real': [-2.]}}}))
            self.assertIsNone(read_energy_log(path, stage='work')[0]['sigma'])
            path.write_text(json.dumps({'ham_t': {'iters': [.1], 'Mean': {'real': [-2.]},
                                                   'Sigma': {'iters': [.2], 'value': [.3]}}}))
            with self.assertRaisesRegex(ValueError, 'iteration values differ'):
                read_energy_log(path, stage='work')

    def export(self, energy, *options):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'tevo_part2.log'
            target = Path(folder) / 'energy.csv'
            source.write_text(json.dumps({'ham_t': energy}))
            subprocess.run([sys.executable, str(EXPORTER), str(source), str(target), *options], check=True,
                           capture_output=True, text=True)
            with target.open(newline='') as stream:
                return list(csv.DictReader(stream))

    def test_historical_observable_level_times(self):
        rows = self.export({'iters': [0.1, 0.15], 'Mean': {'real': [-2.0, -3.0]}, 'Sigma': [0.2, 0.3]})
        self.assertEqual(rows, [{'beta': '0.2', 'energy': '-2.0', 'sigma': '0.2'},
                                {'beta': '0.3', 'energy': '-3.0', 'sigma': '0.3'}])

    def test_nested_component_times(self):
        rows = self.export({'Mean': {'real': {'iters': [0.1], 'value': [-2.0]}},
                            'Sigma': {'iters': [0.1], 'value': [0.2]}})
        self.assertEqual(rows, [{'beta': '0.2', 'energy': '-2.0', 'sigma': '0.2'}])

    def test_identical_restart_boundary_is_only_removed_when_requested(self):
        values = {'iters': [0.1, 0.15, 0.15, 0.2],
                  'Mean': {'real': [-2., -3., -3., -4.]}, 'Sigma': [0.2, 0.3, 0.3, 0.4]}
        self.assertEqual(len(self.export(values)), 4)
        self.assertEqual(len(self.export(values, '--deduplicate-identical')), 3)

    def test_conflicting_restart_boundary_cannot_be_silently_discarded(self):
        values = {'iters': [0.1, 0.1], 'Mean': {'real': [-2., -2.1]}, 'Sigma': [0.2, 0.2]}
        with self.assertRaises(subprocess.CalledProcessError):
            self.export(values, '--deduplicate-identical')


    def test_conflicting_observable_and_component_axes_are_rejected(self):
        values = {'iters': [0.1], 'Mean': {'real': {'iters': [0.2], 'value': [-2.]}}}
        with self.assertRaises(subprocess.CalledProcessError):
            self.export(values)

    def test_conflicting_nested_uncertainty_axes_are_rejected(self):
        values = {'iters': [0.1], 'Mean': {'real': [-2.]},
                  'Sigma': {'value': {'iters': [0.2], 'value': [0.3]}}}
        with self.assertRaises(subprocess.CalledProcessError):
            self.export(values)


if __name__ == '__main__':
    unittest.main()
