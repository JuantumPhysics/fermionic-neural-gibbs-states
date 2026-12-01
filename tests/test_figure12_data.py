"""Test Fig. 12 source energy series, smoothing and log-axis omissions."""
import csv,json,os
from pathlib import Path
import subprocess,sys,tempfile,unittest
import numpy as np
from scipy.signal import savgol_filter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig12 import derive


class Figure12Test(unittest.TestCase):
    def test_series_filter_and_nonpositive_counts(self):
        folder=ROOT/'data'/'fig12';meta=json.loads((folder/'metadata.json').read_text());rows=derive(folder)
        self.assertEqual(len(rows),35000);self.assertEqual(len(meta['run_order']),7)
        counts=[]
        for run in meta['run_order']:
            group=[r for r in rows if r[0]==run];self.assertEqual(len(group),5000)
            self.assertEqual([r[1] for r in group],list(range(5000)))
            e=np.array([r[2] for r in group]);sm=np.array([r[3] for r in group]);np.testing.assert_array_equal(sm,savgol_filter(e+58.9,21,3))
            counts.append(int(np.sum(sm<=0)))
        self.assertEqual(counts,[23,17,0,0,0,0,694])
        self.assertEqual(meta['runs']['3692887']['model_name'],'lastv3')
        self.assertEqual(meta['runs']['3550756']['model_name'],'lastv2')

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'fig12.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig12.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),35000)
            image=Path(folder)/'fig12.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig12.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
