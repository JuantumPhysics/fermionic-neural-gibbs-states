#!/usr/bin/env python3
"""Plot manuscript Fig. 8-left network-width convergence versus iteration."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse,csv
import numpy as np
from scipy.signal import savgol_filter
from plot_fig3 import derive as derive_fig3

DATA=Path(__file__).resolve().parents[1]/'data'
WIDTHS=(24,48,64)


def derive(fig3,fig8):
    shared=derive_fig3(fig3/'energies.csv')
    with (fig8/'additional_energies.csv').open(newline='') as f:extra=list(csv.DictReader(f))
    out=[]
    for width in WIDTHS:
        if width==24:
            out.extend((width,i,e,s) for mu,i,e,s in shared if mu==.95);continue
        group=[r for r in extra if int(r['n_hidden_dim'])==width];x=np.array([int(r['iteration']) for r in group]);e=np.array([float(r['energy']) for r in group])
        if len(x)!=2500 or not np.array_equal(x,np.arange(2500)) or not np.isfinite(e).all():raise ValueError(f'unexpected width {width} data')
        sm=savgol_filter(e+12.87,21,3)
        out.extend((width,int(i),float(en),float(s)) for i,en,s in zip(x,e,sm))
    return out


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig3-data',type=Path,default=DATA/'fig3');p.add_argument('--fig8-data',type=Path,default=DATA/'fig8left');a=p.parse_args()
    rows=derive(a.fig3_data,a.fig8_data)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['n_hidden_dim','iteration','energy','smoothed_energy_plus_12_87']);w.writerows(rows)
    print(f'Wrote {len(rows)} smoothed values to {a.output}')





def plot(fig3,fig8,output):
    rows=derive(fig3,fig8);fig,ax=plt.subplots(figsize=(8,3),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,n in enumerate(WIDTHS):
        group=[r for r in rows if r[0]==n]
        ax.scatter([r[1] for r in group],[r[3] for r in group],s=1,color=colors[i],label=fr'$N_h={n}$')
    ax.set(xlim=(0,2500),yscale='log',xlabel='Iteration',ylabel=r'$\langle\hat H\rangle+12.87$')
    ax.legend(frameon=False,fontsize=8);fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig3-data',type=Path,default=DATA/'fig3');p.add_argument('--fig8-data',type=Path,default=DATA/'fig8left');a=p.parse_args()
    if a.output.exists():p.error('choose a new output path')
    plot(a.fig3_data,a.fig8_data,a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
