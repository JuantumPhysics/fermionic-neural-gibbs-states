"""Test Fig. 3 raw-energy selections and historical smoothing."""
import csv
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
from plot_fig3 import derive,MOMENTA


class Figure3Test(unittest.TestCase):
    def test_complete_series_and_filter(self):
        path=ROOT/'data'/'fig3'/'energies.csv';rows=derive(path);self.assertEqual(len(rows),12500)
        for mu in MOMENTA:
            group=[r for r in rows if r[0]==mu];self.assertEqual(len(group),2500)
            self.assertEqual([r[1] for r in group],list(range(2500)))
            en=np.array([r[2] for r in group]);sm=np.array([r[3] for r in group])
            np.testing.assert_array_equal(sm,savgol_filter(en+12.87,21,3))
            self.assertTrue(np.all(sm>0))
        group=[r for r in rows if r[0]==.95]
        self.assertAlmostEqual(group[0][3],24.332954323375358,places=12)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'fig3.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig3.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),12500)
            image=Path(folder)/'fig3.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig3.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
