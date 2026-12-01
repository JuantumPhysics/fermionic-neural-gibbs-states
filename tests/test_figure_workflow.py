"""Exercise grouped figure entry points and validate notebook source cells."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / 'analysis'
sys.path.insert(0, str(ANALYSIS))
from figure_workflow import GROUPS, PANELS, DEFAULTS


class FigureWorkflowTest(unittest.TestCase):
    def test_group_coverage_and_notebook_code(self):
        self.assertEqual(set().union(*map(set, GROUPS.values())), set(PANELS))
        self.assertNotIn('14spatial', DEFAULTS['l4'])
        notebooks = {'benchmark_L4_figures': 'l4', 'hubbard_L8_figures': 'l8',
                     'optimization_figures': 'optimization'}
        for name, group in notebooks.items():
            notebook = json.loads((ROOT / 'notebooks' / f'{name}.ipynb').read_text())
            self.assertEqual(notebook['nbformat'], 4)
            source = '\n'.join(''.join(cell['source']) for cell in notebook['cells']
                               if cell['cell_type'] == 'code')
            ast.parse(source)
            for panel in GROUPS[group]:
                self.assertIn(f'render_panel("{panel}"', source)

    def test_lists_selected_plots_and_overwrite_protection(self):
        env = dict(os.environ, MPLBACKEND='Agg')
        for entry, panel in (('benchmark_L4_figures.py', '1a'),
                             ('hubbard_L8_figures.py', '2d'),
                             ('optimization_figures.py', '3')):
            with self.subTest(entry=entry), tempfile.TemporaryDirectory() as tmp:
                command = [sys.executable, str(ANALYSIS / entry)]
                listing = subprocess.run(command + ['--list'], check=True, capture_output=True, text=True, env=env)
                self.assertIn(panel, listing.stdout)
                plot_command = command + [panel, '--format', 'png', '--output-dir', tmp]
                subprocess.run(plot_command, check=True, capture_output=True, text=True, env=env)
                image = Path(tmp) / f'fig{panel}.png'
                self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
                original = image.read_bytes()
                result = subprocess.run(plot_command, capture_output=True, text=True, env=env)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(image.read_bytes(), original)

    def test_wrong_group_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, str(ANALYSIS / 'benchmark_L4_figures.py'),
                                     '2a', '--output-dir', tmp], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('unknown panel', result.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
