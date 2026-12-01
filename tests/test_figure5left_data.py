"""Test Fig. 5-left run selection and historical smoothing."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from scipy.signal import savgol_filter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig5left import derive,SIZES


class Figure5LeftTest(unittest.TestCase):
    def test_series_selection_and_smoothing(self):
        path=ROOT/'data'/'fig5left'/'energies.csv';rows=derive(path);self.assertEqual(len(rows),12500)
        for n in SIZES:
            group=[r for r in rows if r[0]==n];self.assertEqual(len(group),2500)
            self.assertEqual([r[1] for r in group],list(range(2500)))
            np.testing.assert_array_equal([r[3] for r in group],savgol_filter(np.array([r[2] for r in group])+12.87,21,3))
        meta=json.loads((ROOT/'data'/'fig5left'/'metadata.json').read_text())
        self.assertEqual(meta['runs']['gs_L4x4_N7x7_V6.5_s1_3520824']['n_samples'],1024)
        self.assertNotIn('gs_L4x4_N7x7_V6.5_s1_3520846',meta['runs'])

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'values.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig5left.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),12500)
            image=Path(folder)/'fig5.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig5left.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
