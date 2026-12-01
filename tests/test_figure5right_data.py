"""Test Fig. 5-right elapsed-time supplement and plotting."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig5right import derive,SIZES
from plot_fig5left import derive as derive_left


class Figure5RightTest(unittest.TestCase):
    def test_aligned_times_and_shared_smoothed_energies(self):
        left=ROOT/'data'/'fig5left';rows=derive(left,ROOT/'data'/'fig5right');reference=derive_left(left/'energies.csv')
        self.assertEqual(len(rows),12500);self.assertEqual(SIZES,(512,256,1024,2048,4096))
        for n in SIZES:
            group=[r for r in rows if r[0]==n];ref=[r for r in reference if r[0]==n]
            self.assertEqual(len(group),2500);self.assertEqual(group[0][2],0.)
            self.assertTrue(all(b[2]>=a[2] for a,b in zip(group,group[1:])))
            self.assertEqual([(r[1],r[3],r[4]) for r in group],[(r[1],r[2],r[3]) for r in ref])
        u4096=[r for r in rows if r[0]==4096];self.assertAlmostEqual(u4096[-1][2],47.35698405)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'times.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig5right.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),12500)
            image=Path(folder)/'figure.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig5right.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
