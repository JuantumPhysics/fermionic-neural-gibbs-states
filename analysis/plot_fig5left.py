#!/usr/bin/env python3
"""Plot manuscript Fig. 5 left sample-size convergence versus iteration."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import numpy as np
from scipy.signal import savgol_filter

DATA=Path(__file__).resolve().parents[1]/'data'/'fig5left'/'energies.csv'
SIZES=(256,512,1024,2048,4096)


def derive(path):
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    out=[]
    for n in SIZES:
        group=[r for r in rows if int(r['n_samples'])==n];x=np.array([int(r['iteration']) for r in group]);e=np.array([float(r['energy']) for r in group])
        if len(x)!=2500 or not np.array_equal(x,np.arange(2500)) or not np.isfinite(e).all():raise ValueError(f'unexpected M={n} data')
        s=savgol_filter(e+12.87,21,3)
        out.extend((n,int(i),float(en),float(sm)) for i,en,sm in zip(x,e,s))
    return out


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--input',type=Path,default=DATA);a=p.parse_args()
    if a.output.resolve()==a.input.resolve():p.error('output must differ from input')
    rows=derive(a.input)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['n_samples','iteration','energy','smoothed_energy_plus_12_87']);w.writerows(rows)
    print(f'Wrote {len(rows)} smoothed values to {a.output}')





def plot(data,output):
    rows=derive(data);fig,ax=plt.subplots(figsize=(8,3),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,n in enumerate(SIZES):
        group=[r for r in rows if r[0]==n]
        ax.scatter([r[1] for r in group],[r[3] for r in group],s=1,color=colors[i],label=fr'$M={n}$')
    ax.set(xlim=(0,2500),yscale='log',xlabel='Iteration',ylabel=r'$\langle\hat H\rangle+12.87$')
    ax.legend(frameon=False,fontsize=8);fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--input',type=Path,default=DATA);a=p.parse_args()
    if a.output.exists() or a.output.resolve()==a.input.resolve():p.error('choose a new output path different from input')
    plot(a.input,a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
