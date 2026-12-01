#!/usr/bin/env python3
"""Plot Fig. 15 energy differences, using the dQMC reference."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

DATA=Path(__file__).resolve().parents[1]/'data'
CASES=((2.,26),(2.,28),(4.,26),(6.5,26))


def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def derive(fig2a, supplement):
    nqs=read(fig2a/'nqs.csv');qmc=read(fig2a/'dqmc.csv');tail=read(supplement/'dqmc_tail.csv');out=[]
    for u,n in CASES:
        samples=[r for r in nqs if float(r['U'])==u and int(r['n_per_spin'])==n and r['stage']=='cooling']
        points=[r for r in qmc if float(r['U'])==u and int(r['n_per_spin'])==n and float(r['beta'])<=3.]
        extra=[r for r in tail if float(r['U'])==u and int(r['n_per_spin'])==n]
        if not samples or not points or not extra:raise ValueError(f'missing NQS or dQMC points for U={u}, N={n}')
        frame=pd.DataFrame([{'beta':float(r['beta']),'energy':float(r['energy'])} for r in points])
        # Average multiple dQMC runs at each beta.
        visible=frame.groupby('beta',as_index=False).agg(energy=('energy','mean')).sort_values('beta')
        extra=pd.DataFrame([{'beta':float(r['beta']),'energy':float(r['energy_mean'])} for r in extra])
        ref=pd.concat([visible,extra]).sort_values('beta')
        kb=ref.beta.to_numpy();ke=ref.energy.to_numpy()
        b=np.array([float(r['beta']) for r in samples]);en=np.array([float(r['energy']) for r in samples]);sn=np.array([float(r['sigma']) for r in samples])
        if any(not np.all(np.isfinite(a)) for a in (kb,ke,b,en,sn)) or np.any(np.diff(kb)<=0) or np.any(sn<0):
            raise ValueError(f'invalid values or duplicated dQMC knots for U={u}, N={n}')
        if min(b)<min(kb) or max(b)>max(kb):raise ValueError('extrapolation is disabled')
        eq=interp1d(kb,ke,kind='cubic')(b)
        out.extend((u,n,float(beta),float(e),float(s),float(refe),float((e-refe)/64),float(s/64)) for beta,e,s,refe in zip(b,en,sn,eq))
    return out


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig2a-data',type=Path,default=DATA/'fig2a');p.add_argument('--supplement',type=Path,default=DATA/'fig15');a=p.parse_args()
    rows=derive(a.fig2a_data,a.supplement)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['U','n_per_spin','beta','energy_nqs','sigma_nqs','energy_dqmc','difference_per_site','sigma_nqs_per_site']);w.writerows(rows)
    print(f'Wrote {len(rows)} Fig. 15 comparisons to {a.output}')





def plot(fig2a,supplement,output):
    rows=derive(fig2a,supplement);fig,ax=plt.subplots(figsize=(4,3),constrained_layout=True)
    ax.axhline(0,color='black',linewidth=1);colors=plt.get_cmap('tab20').colors
    for i,(u,n) in enumerate(CASES):
        group=[r for r in rows if r[0]==u and r[1]==n];doping=100*(1-2*n/64)
        ax.errorbar([r[2] for r in group],[r[6] for r in group],yerr=[r[7] for r in group],
                    fmt='.',linestyle='none',markersize=1,color=colors[i],label=fr'$U={u:.1f},\ \delta={doping:.1f}\%$')
    ax.set(xlim=(0,3),ylim=(-.025,.025),xlabel=r'$\beta$',ylabel=r'$\Delta e$')
    ax.legend(loc='lower right',frameon=False,fontsize=7);fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig2a-data',type=Path,default=DATA/'fig2a');p.add_argument('--supplement',type=Path,default=DATA/'fig15');a=p.parse_args()
    if a.output.exists():p.error('choose a new output path')
    plot(a.fig2a_data,a.supplement,a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
