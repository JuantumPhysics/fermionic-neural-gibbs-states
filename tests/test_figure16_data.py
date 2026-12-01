"""Validate Fig. 16 individual sign rows and standalone plotting."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class Figure16Test(unittest.TestCase):
    def test_sign_rows_preserve_individual_runs(self):
        with (ROOT/'data'/'fig16'/'sign.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),65)
        u4=[r for r in rows if float(r['U'])==4];u65=[r for r in rows if float(r['U'])==6.5]
        self.assertEqual((len(u4),len(u65)),(39,26))
        self.assertLess(len({r['beta'] for r in u4}),len(u4))
        self.assertEqual(len({r['source'] for r in rows}),65)
        self.assertTrue(all(float(r['beta'])<=3 and float(r['sign_std'])>=0 for r in rows))
        last=next(r for r in u65 if float(r['beta'])==3.)
        self.assertAlmostEqual(float(last['average_sign']),.7094875)
        self.assertAlmostEqual(float(last['sign_std']),.00107825)

    def test_standalone_plot_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');image=Path(folder)/'fig16.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig16.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
