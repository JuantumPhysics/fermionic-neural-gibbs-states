#!/usr/bin/env python3
"""Plot Fig. 3 SPRING momentum convergence from bundled energy data."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import numpy as np
from scipy.signal import savgol_filter

DATA=Path(__file__).resolve().parents[1]/'data'/'fig3'/'energies.csv'
MOMENTA=(.95,.9,.8,.6,0.)


def derive(path):
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    result=[]
    for mu in MOMENTA:
        group=[r for r in rows if float(r['momentum'])==mu]
        x=np.array([int(r['iteration']) for r in group]);e=np.array([float(r['energy']) for r in group])
        if len(x)!=2500 or not np.array_equal(x,np.arange(2500)) or not np.isfinite(e).all():
            raise ValueError(f'unexpected data for momentum {mu}')
        # First add 12.87, then smooth the entire
        # series with SciPy's default edge interpolation before x-axis clipping.
        shifted=savgol_filter(e+12.87,21,3)
        result.extend((mu,int(i),float(en),float(y)) for i,en,y in zip(x,e,shifted))
    return result


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--input',type=Path,default=DATA);a=p.parse_args()
    if a.input.resolve()==a.output.resolve():p.error('output must differ from input')
    rows=derive(a.input)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['momentum','iteration','energy','smoothed_energy_plus_12_87']);w.writerows(rows)
    print(f'Wrote {len(rows)} smoothed values to {a.output}')





def plot(data,output):
    rows=derive(data);fig,ax=plt.subplots(figsize=(8,3),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,mu in enumerate(MOMENTA):
        group=[r for r in rows if r[0]==mu]
        ax.scatter([r[1] for r in group],[r[3] for r in group],s=1,color=colors[i],label=fr'$\mu={mu}$')
    ax.set(xlim=(0,2500),yscale='log',xlabel='Iteration',ylabel=r'$\langle\hat H\rangle+12.87$')
    ax.legend(frameon=False);fig.savefig(output);plt.close(fig)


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
