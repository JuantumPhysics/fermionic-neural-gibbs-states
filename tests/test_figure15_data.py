"""Test Fig. 15 grouped off-axis knots, errors and standalone plot."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig15 import derive


class Figure15Test(unittest.TestCase):
    def test_full_spline_knots_and_errors(self):
        folder=ROOT/'data'/'fig15'
        with (folder/'dqmc_tail.csv').open(newline='') as f:tail=list(csv.DictReader(f))
        self.assertEqual(len(tail),27)
        selected=[r for r in tail if float(r['U'])==2 and int(r['n_per_spin'])==26 and float(r['beta'])==3.25]
        self.assertEqual(len(selected),1);self.assertEqual(int(selected[0]['n_runs']),3)
        rows=derive(ROOT/'data'/'fig2a',folder)
        self.assertEqual(len(rows),1126)
        for u,n,_,en,sigma,eq,delta,error in rows:
            self.assertEqual(delta,(en-eq)/64);self.assertEqual(error,sigma/64)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'fig15.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig15.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),1126)
            image=Path(folder)/'fig15.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig15.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
