"""Test Fig. 6 shared burn-in run and original smoothing."""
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
from plot_fig6 import derive


class Figure6Test(unittest.TestCase):
    def test_series_and_filter(self):
        rows=derive(ROOT/'data'/'fig3',ROOT/'data'/'fig6');self.assertEqual(len(rows),7500)
        for burn in (1,4,16):
            group=[r for r in rows if r[0]==burn];self.assertEqual(len(group),2500)
            self.assertEqual([r[1] for r in group],list(range(2500)))
            np.testing.assert_array_equal([r[3] for r in group],savgol_filter(np.array([r[2] for r in group])+12.87,21,3))
        with (ROOT/'data'/'fig3'/'energies.csv').open(newline='') as f:
            shared=[float(r['energy']) for r in csv.DictReader(f) if float(r['momentum'])==.95]
        self.assertEqual([r[2] for r in rows if r[0]==4],shared)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'fig6.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig6.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),7500)
            image=Path(folder)/'fig6.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig6.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
