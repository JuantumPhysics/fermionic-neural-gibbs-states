"""Test the historical two-factor, two-stage integrated-loss calculation."""
import csv,json,os
from pathlib import Path
import subprocess,sys,tempfile,unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig10 import derive,MODELS


class Figure10Test(unittest.TestCase):
    def test_historical_cumulative_convention(self):
        rows=derive(ROOT/'data'/'fig10'/'inner_losses.csv');self.assertEqual(len(rows),600)
        for model in MODELS:
            for op in (0,1):
                group=[r for r in rows if r[0]==model and r[2]==op];self.assertEqual(len(group),150)
                self.assertEqual([r[1] for r in group[:20]],['work']*20)
                self.assertTrue(all(abs(r[5]-.005)<1e-12 for r in group))
                # Original computes stage cumsums separately and carries the
                # work-stage total into cooling (which matters for roundoff).
                first=np.cumsum([r[4]*r[5] for r in group[:20]])
                second=np.cumsum([r[4]*r[5] for r in group[20:]])+first[-1]
                np.testing.assert_array_equal([r[6] for r in group],np.r_[first,second])
        meta=json.loads((ROOT/'data'/'fig10'/'metadata.json').read_text())['configs']
        a=meta['tf_L8x8_N26x26_V0.0x6.5_s1_3645165'];b=meta['tf_L8x8_N26x26_V0.0x6.5_s1_3719146']
        self.assertFalse(a['use_edge_int_field_present']);self.assertFalse(b['use_edge_int'])
        self.assertEqual((a['thermal_n_iters'],b['thermal_n_iters']),(150,125))

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'fig10.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig10.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),600)
            image=Path(folder)/'fig10.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig10.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
