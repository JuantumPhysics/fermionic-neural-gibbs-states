"""Test Fig. 14 local-doublon data and interpolation/plot pipeline."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig14 import derive


class Figure14Test(unittest.TestCase):
    def test_data_and_reference(self):
        folder=ROOT/'data'/'fig14'
        with (folder/'tpq_doublon.csv').open(newline='') as f: knots=list(csv.DictReader(f))
        rows=derive(folder)
        self.assertEqual(len(rows),1143)
        for u in (1,2,4):
            group=[r for r in rows if r[0]==u]; ref=[r for r in knots if int(r['U'])==u]
            self.assertEqual(len(group),381);self.assertEqual(len(ref),25)
            self.assertEqual(float(ref[-1]['beta']),8.)
            self.assertTrue(all(0<=r[2]<=1 for r in group))
        u1=[r for r in rows if r[0]==1]
        self.assertEqual(u1[0][2],.1875)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');target=Path(folder)/'doublon.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig14.py'), '--export-data',str(target)],check=True,capture_output=True,env=env)
            with target.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),1143)
            image=Path(folder)/'fig14.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig14.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':
    unittest.main()
