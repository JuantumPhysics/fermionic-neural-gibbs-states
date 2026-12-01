#!/usr/bin/env python3
"""Replot Fig. 14, using the NQS site-11 estimator."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import numpy as np
from scipy.interpolate import interp1d

DATA = Path(__file__).resolve().parents[1] / 'data' / 'fig14'


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def derive(folder):
    nqs=read(folder/'nqs_site11.csv');tpq=read(folder/'tpq_doublon.csv');result=[]
    for u in (4,2,1):
        a=[r for r in nqs if int(r['U'])==u];b=sorted([r for r in tpq if int(r['U'])==u],key=lambda r:float(r['beta']))
        if not a or len(b)<4: raise ValueError(f'U={u}: missing measurements or TPQ knots')
        x=np.array([float(r['beta']) for r in a]); y=np.array([float(r['doublon_site11']) for r in a])
        k=np.array([float(r['beta']) for r in b]); v=np.array([float(r['doublon_spatial_average']) for r in b])
        if not all(np.all(np.isfinite(z)) for z in (x,y,k,v)) or np.any(np.diff(k)<=0):
            raise ValueError(f'U={u}: non-finite values or duplicate beta knots')
        if min(x)<k[0] or max(x)>k[-1]: raise ValueError(f'U={u}: reference extrapolation is disabled')
        reference=interp1d(k,v,kind='cubic')(x)
        result.extend((u,float(beta),float(site),float(ref)) for beta,site,ref in zip(x,y,reference))
    return result


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--data-dir',type=Path,default=DATA);a=p.parse_args()
    rows=derive(a.data_dir)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['U','beta','nqs_doublon_site11','tpq_doublon_spatial_average']);w.writerows(rows)
    print(f'Wrote {len(rows)} Fig. 14 comparisons to {a.output}')





def plot(folder,output):
    rows=derive(folder);fig,ax=plt.subplots(figsize=(4,3),constrained_layout=True)
    colors=plt.get_cmap('tab20').colors
    for i,u in enumerate((4,2,1)):
        group=[r for r in rows if r[0]==u]
        ax.scatter([r[1] for r in group],[r[2] for r in group],s=1,color=colors[i])
        ax.plot([r[1] for r in group],[r[3] for r in group],lw=3,color=colors[i],label=fr'$U={u}$')
    ax.set(xlim=(0,4),ylim=(0,.209326171875),xlabel=r'$\beta$',ylabel=r'$\langle \hat d\rangle_\beta$')
    ax.legend(frameon=False);fig.savefig(output);plt.close(fig)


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
