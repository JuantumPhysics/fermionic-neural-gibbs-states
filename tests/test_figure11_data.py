"""Test Fig. 11 learning-rate series and historical smoothing."""
import csv,os
from pathlib import Path
import subprocess,sys,tempfile,unittest
import numpy as np
from scipy.signal import savgol_filter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig11 import derive,RATES


class Figure11Test(unittest.TestCase):
    def test_series_and_filter(self):
        rows=derive(ROOT/'data'/'fig3',ROOT/'data'/'fig11');self.assertEqual(len(rows),10000);self.assertEqual(RATES,(.01,.02,.002,.005))
        for lr in RATES:
            group=[r for r in rows if r[0]==lr];self.assertEqual(len(group),2500)
            self.assertEqual([r[1] for r in group],list(range(2500)))
            np.testing.assert_array_equal([r[3] for r in group],savgol_filter(np.array([r[2] for r in group])+12.87,21,3))
        with (ROOT/'data'/'fig3'/'energies.csv').open(newline='') as f:shared=[float(r['energy']) for r in csv.DictReader(f) if float(r['momentum'])==.95]
        self.assertEqual([r[2] for r in rows if r[0]==.01],shared)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'fig11.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig11.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),10000)
            image=Path(folder)/'fig11.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig11.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
