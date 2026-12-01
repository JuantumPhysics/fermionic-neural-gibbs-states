#!/usr/bin/env python3
"""Plot Fig. 12 L8 hyperparameter convergence from clean data."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse,csv,json
import numpy as np
from scipy.signal import savgol_filter

DATA=Path(__file__).resolve().parents[1]/'data'/'fig12'


def derive(folder):
    meta=json.loads((folder/'metadata.json').read_text())
    with (folder/'energies.csv').open(newline='') as f:values=list(csv.DictReader(f))
    out=[]
    for run in meta['run_order']:
        group=[r for r in values if r['run_id']==run];x=np.array([int(r['iteration']) for r in group]);e=np.array([float(r['energy']) for r in group])
        if len(x)!=5000 or not np.array_equal(x,np.arange(5000)) or not np.isfinite(e).all():raise ValueError(f'unexpected {run} energy sequence')
        s=savgol_filter(e+58.9,21,3)
        out.extend((run,int(i),float(en),float(sm)) for i,en,sm in zip(x,e,s))
    return out


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--data-dir',type=Path,default=DATA);a=p.parse_args()
    rows=derive(a.data_dir)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['run_id','iteration','energy','smoothed_energy_plus_58_9']);w.writerows(rows)
    print(f'Wrote {len(rows)} smoothed values to {a.output}')





def plot(folder,output):
    meta=json.loads((folder/'metadata.json').read_text());rows=derive(folder);fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,run in enumerate(meta['run_order']):
        c=meta['runs'][run];group=[r for r in rows if r[0]==run]
        label=fr"$N_s={c['n_samples']},\ N_L={c['n_layers']},\ N_h={c['n_hidden_dim']},\ N_H={c['n_heads']}$"
        # Retain the source values: Matplotlib's logarithmic axis does not draw
        # nonpositive shifted estimates.
        ax.scatter([r[1] for r in group],[r[3] for r in group],s=2,color=colors[i],label=label)
    ax.set(yscale='log',xlabel='Iteration',ylabel=r'$\langle\hat H\rangle+58.90$')
    ax.legend(frameon=False,fontsize=8);fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--data-dir',type=Path,default=DATA);a=p.parse_args()
    if a.output.exists():p.error('choose a new output path')
    plot(a.data_dir,a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
