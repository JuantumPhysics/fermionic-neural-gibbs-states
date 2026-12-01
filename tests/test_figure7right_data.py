"""Test Fig. 7-right elapsed-time supplement and shared energies."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig7right import derive,DEPTHS
from plot_fig7left import derive as derive_left


class Figure7RightTest(unittest.TestCase):
    def test_alignment_and_shared_energies(self):
        fig3=ROOT/'data'/'fig3';left=ROOT/'data'/'fig7left';right=ROOT/'data'/'fig7right'
        rows=derive(fig3,left,right);reference=derive_left(fig3,left)
        self.assertEqual(len(rows),10000);self.assertEqual(DEPTHS,(4,3,2,1))
        for n in DEPTHS:
            group=[r for r in rows if r[0]==n];ref=[r for r in reference if r[0]==n]
            self.assertEqual(len(group),2500);self.assertEqual(group[0][2],0.)
            self.assertTrue(all(b[2]>=a[2] for a,b in zip(group,group[1:])))
            self.assertEqual([(r[1],r[3],r[4]) for r in group],[(r[1],r[2],r[3]) for r in ref])
        depth4=[r for r in rows if r[0]==4];self.assertAlmostEqual(depth4[-1][2],37.39920858333333)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'times.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig7right.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),10000)
            image=Path(folder)/'figure.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig7right.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
