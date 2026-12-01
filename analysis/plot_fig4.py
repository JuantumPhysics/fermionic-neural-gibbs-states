#!/usr/bin/env python3
"""Plot Fig. 4 momentum versus sample-size convergence."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import numpy as np
from scipy.signal import savgol_filter
from plot_fig3 import derive as derive_fig3

DATA=Path(__file__).resolve().parents[1]/'data'


def derive(fig3,fig4):
    shared=derive_fig3(fig3/'energies.csv');out=[]
    for mu in (.95,.8,.6):
        out.extend((mu,1024,i,e,s) for m,i,e,s in shared if m==mu)
    with (fig4/'additional_energies.csv').open(newline='') as f:extra=list(csv.DictReader(f))
    for n in (1024,2048,4096):
        group=[r for r in extra if int(r['n_samples'])==n];x=np.array([int(r['iteration']) for r in group]);e=np.array([float(r['energy']) for r in group])
        if len(x)!=2500 or not np.array_equal(x,np.arange(2500)) or not np.isfinite(e).all():raise ValueError(f'unexpected M={n} data')
        s=savgol_filter(e+12.87,21,3)
        out.extend((0.,n,int(i),float(en),float(sm)) for i,en,sm in zip(x,e,s))
    return out


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig3-data',type=Path,default=DATA/'fig3');p.add_argument('--fig4-data',type=Path,default=DATA/'fig4');a=p.parse_args()
    rows=derive(a.fig3_data,a.fig4_data)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['momentum','n_samples','iteration','energy','smoothed_energy_plus_12_87']);w.writerows(rows)
    print(f'Wrote {len(rows)} smoothed values to {a.output}')





def plot(fig3,fig4,output):
    rows=derive(fig3,fig4);fig,ax=plt.subplots(figsize=(8,3),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,(mu,n) in enumerate(((.95,1024),(.8,1024),(.6,1024),(0.,1024),(0.,2048),(0.,4096))):
        group=[r for r in rows if r[0]==mu and r[1]==n]
        ax.scatter([r[2] for r in group],[r[4] for r in group],s=1,color=colors[i],label=fr'$\mu={mu},\ M={n}$')
    ax.set(xlim=(0,2500),yscale='log',xlabel='Iteration',ylabel=r'$\langle\hat H\rangle+12.87$')
    ax.legend(frameon=False,fontsize=8);fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig3-data',type=Path,default=DATA/'fig3');p.add_argument('--fig4-data',type=Path,default=DATA/'fig4');a=p.parse_args()
    if a.output.exists():p.error('choose a new output path')
    plot(a.fig3_data,a.fig4_data,a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
