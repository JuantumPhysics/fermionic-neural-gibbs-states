"""Test Fig. 4's shared and distinct run selection and smoothing."""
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
from plot_fig4 import derive


class Figure4Test(unittest.TestCase):
    def test_run_selection_and_smoothing(self):
        rows=derive(ROOT/'data'/'fig3',ROOT/'data'/'fig4');self.assertEqual(len(rows),15000)
        for mu,n in ((.95,1024),(.8,1024),(.6,1024),(0.,1024),(0.,2048),(0.,4096)):
            group=[r for r in rows if r[0]==mu and r[1]==n];self.assertEqual(len(group),2500)
            self.assertEqual([r[2] for r in group],list(range(2500)))
            np.testing.assert_array_equal([r[4] for r in group],savgol_filter(np.array([r[3] for r in group])+12.87,21,3))
        with (ROOT/'data'/'fig3'/'energies.csv').open(newline='') as f:old=[r for r in csv.DictReader(f) if float(r['momentum'])==0.]
        fig4_zero=[r for r in rows if r[0]==0. and r[1]==1024]
        self.assertNotEqual(float(old[0]['energy']),fig4_zero[0][3])

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'fig4.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig4.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),15000)
            image=Path(folder)/'fig4.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig4.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
