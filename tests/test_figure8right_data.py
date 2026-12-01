"""Test Fig. 8-right shared run timing and elapsed-time plot."""
import csv,os
from pathlib import Path
import subprocess,sys,tempfile,unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from plot_fig8right import derive,WIDTHS
from plot_fig8left import derive as derive_left


class Figure8RightTest(unittest.TestCase):
    def test_shared_time_and_energies(self):
        data=ROOT/'data';rows=derive(data/'fig3',data/'fig8left',data/'fig7right',data/'fig8right');ref=derive_left(data/'fig3',data/'fig8left')
        self.assertEqual(len(rows),7500);self.assertEqual(WIDTHS,(24,48,64))
        for width in WIDTHS:
            group=[r for r in rows if r[0]==width];left=[r for r in ref if r[0]==width]
            self.assertEqual(len(group),2500);self.assertEqual(group[0][2],0.)
            self.assertTrue(all(b[2]>=a[2] for a,b in zip(group,group[1:])))
            self.assertEqual([(r[1],r[3],r[4]) for r in group],[(r[1],r[2],r[3]) for r in left])
        with (data/'fig7right'/'elapsed_minutes.csv').open(newline='') as f:
            shared=[float(r['elapsed_minutes']) for r in csv.DictReader(f) if int(r['n_layers'])==2]
        self.assertEqual([r[2] for r in rows if r[0]==24],shared)

    def test_standalone_plot_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            env=dict(os.environ,MPLBACKEND='Agg');out=Path(folder)/'times.csv'
            subprocess.run([sys.executable,str(ROOT/'analysis'/'plot_fig8right.py'), '--export-data',str(out)],check=True,capture_output=True,env=env)
            with out.open(newline='') as f:self.assertEqual(len(list(csv.DictReader(f))),7500)
            image=Path(folder)/'figure.png';cmd=[sys.executable,str(ROOT/'analysis'/'plot_fig8right.py'),str(image)]
            subprocess.run(cmd,check=True,capture_output=True,env=env)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True,env=env).returncode,0)


if __name__=='__main__':unittest.main()
