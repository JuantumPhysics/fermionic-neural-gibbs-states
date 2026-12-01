"""Check Fig. 13 denominators, normalization and interpolation safeguards."""
import unittest
import csv
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from analysis.fig13_energy_diagnostics import diagnostics, validate_reference_metadata
from analysis.plot_fig13left import derive


class Figure13DiagnosticsTest(unittest.TestCase):
    def test_manuscript_uncertainty_and_reference_energy(self):
        beta = np.array([0.5, 1.5])
        ref, ref_err, z, per_site, relative = diagnostics(
            beta, [2.0, 4.0], [3.0, 3.0], [0., 1., 2., 3.],
            [0., 1., 2., 3.], [4., 4., 4., 4.], -1., 4)
        np.testing.assert_allclose(ref, beta)
        np.testing.assert_allclose(ref_err, 4.)
        np.testing.assert_allclose(z, (np.array([2., 4.])-beta)/5.)
        np.testing.assert_allclose(per_site, (np.array([2., 4.])-beta)/4.)
        np.testing.assert_allclose(relative, (np.array([2., 4.])-beta)/(beta+1.))

    def test_extrapolation_requires_explicit_opt_in(self):
        args = ([4.], [5.], [1.], [0., 1., 2., 3.], [0., 1., 2., 3.],
                [1., 1., 1., 1.], -1., 4)
        with self.assertRaisesRegex(ValueError, 'outside TPQ'):
            diagnostics(*args)
        self.assertAlmostEqual(diagnostics(*args, allow_extrapolation=True)[0][0], 4.)

    def test_reference_metadata_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            tpq, gs = Path(folder) / 'tpq.csv', Path(folder) / 'gs.csv'
            tpq.write_text('U,Lx,Ly\n4,4,4\n')
            gs.write_text('U,Lx,Ly\n2,4,4\n')
            with self.assertRaisesRegex(ValueError, 'disagree for U'):
                validate_reference_metadata(tpq, gs, 16)
            gs.write_text('U,Lx,Ly\n4,4,4\n')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                validate_reference_metadata(tpq, gs, 9)
            validate_reference_metadata(tpq, gs, 16)

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder) / 'result'
            output = Path(str(prefix) + '_diagnostics.csv')
            output.write_text('keep this')
            script = Path(__file__).resolve().parents[1] / 'analysis/fig13_energy_diagnostics.py'
            process = subprocess.run([sys.executable, str(script), '--nqs', str(output),
                                      '--tpq', str(prefix), '--ground-state', str(prefix),
                                      '--n-sites', '16', '--output-prefix', str(prefix)],
                                     text=True, capture_output=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('output already exists or matches an input', process.stderr)
            self.assertEqual(output.read_text(), 'keep this')

    def test_packaged_references_match_figure_and_validate_cli(self):
        root = Path(__file__).resolve().parents[1]
        script = root / 'analysis/fig13_energy_diagnostics.py'
        expected = derive(root / 'data/fig1c', root / 'data/fig13left')
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for u in (1, 2, 4):
                points = [row for row in expected if row[0] == u][:3]
                nqs = folder / f'nqs{u}.csv'
                with nqs.open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(('beta', 'energy', 'sigma'))
                    writer.writerows((b, e, s) for _, b, e, s, *_ in points)
                prefix = folder / f'result{u}'
                base = [sys.executable, str(script), '--nqs', str(nqs), '--n-sites', '16',
                        '--output-prefix', str(prefix)]
                subprocess.run(base + ['--packaged-u', str(u)], check=True, capture_output=True, text=True)
                with Path(str(prefix) + '_diagnostics.csv').open(newline='') as handle:
                    rows = list(csv.DictReader(handle))
                for row, (_, _, _, _, ref, ref_sigma, z) in zip(rows, points):
                    np.testing.assert_allclose([float(row['tpq_energy']), float(row['tpq_sigma']),
                                                float(row['z_score'])], [ref, ref_sigma, z])
                self.assertTrue(Path(str(prefix) + '_diagnostics.png').is_file())
            for extra in (['--packaged-u', '1', '--tpq', 'x'],
                          ['--packaged-u', '1', '--ground-state', 'x'],
                          ['--packaged-u', '3'], [], ['--tpq', 'x']):
                result = subprocess.run(base + extra, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0, extra)
            wrong_sites = base.copy()
            wrong_sites[wrong_sites.index('--n-sites') + 1] = '4'
            result = subprocess.run(wrong_sites + ['--packaged-u', '1'], capture_output=True, text=True)
            self.assertIn('requires --n-sites 16', result.stderr)

    def test_custom_references_still_run(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            nqs, tpq, ground = (folder / name for name in ('nqs.csv', 'tpq.csv', 'ground.csv'))
            nqs.write_text('beta,energy,sigma\n1,3,3\n')
            tpq.write_text('beta,E,E_err\n0,0,4\n1,1,4\n2,2,4\n3,3,4\n')
            ground.write_text('E0\n-1\n')
            prefix = folder / 'custom'
            subprocess.run([sys.executable, str(root / 'analysis/fig13_energy_diagnostics.py'),
                            '--nqs', str(nqs), '--tpq', str(tpq), '--ground-state', str(ground),
                            '--n-sites', '4', '--output-prefix', str(prefix)],
                           check=True, capture_output=True, text=True)
            with Path(str(prefix) + '_diagnostics.csv').open(newline='') as handle:
                result = next(csv.DictReader(handle))
            self.assertAlmostEqual(float(result['z_score']), 0.4)


if __name__ == '__main__':
    unittest.main()
