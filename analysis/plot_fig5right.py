#!/usr/bin/env python3
"""Plot Fig. 5 right smoothed energies against measured elapsed minutes."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import math
from plot_fig5left import derive as derive_left

DATA=Path(__file__).resolve().parents[1]/'data'
SIZES=(512,256,1024,2048,4096)


def derive(fig5left,fig5right):
    values=derive_left(fig5left/'energies.csv')
    with (fig5right/'elapsed_minutes.csv').open(newline='') as f:times=list(csv.DictReader(f))
    output=[]
    for n in SIZES:
        e=[r for r in values if r[0]==n]; t=[r for r in times if int(r['n_samples'])==n]
        if len(t)!=2500 or [int(r['iteration']) for r in t]!=[r[1] for r in e]:raise ValueError(f'M={n}: elapsed times do not align with energy')
        minutes=[float(r['elapsed_minutes']) for r in t]
        if any(not math.isfinite(v) for v in minutes) or minutes[0]!=0 or any(b<a for a,b in zip(minutes,minutes[1:])):raise ValueError(f'M={n}: invalid elapsed times')
        output.extend((n,i,minute,raw,smoothed) for (_,i,raw,smoothed),minute in zip(e,minutes))
    return output


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig5left-data',type=Path,default=DATA/'fig5left');p.add_argument('--fig5right-data',type=Path,default=DATA/'fig5right');a=p.parse_args()
    rows=derive(a.fig5left_data,a.fig5right_data)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['n_samples','iteration','elapsed_minutes','energy','smoothed_energy_plus_12_87']);w.writerows(rows)
    print(f'Wrote {len(rows)} walltime values to {a.output}')





def plot(left,right,output):
    rows=derive(left,right);fig,ax=plt.subplots(figsize=(8,3),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,n in enumerate(SIZES):
        group=[r for r in rows if r[0]==n]
        ax.scatter([r[2] for r in group],[r[4] for r in group],s=1,color=colors[i],label=fr'$M={n}$')
    ax.set(yscale='log',xlabel='Elapsed time (mins)',ylabel=r'$\langle\hat H\rangle+12.87$')
    ax.legend(frameon=False,fontsize=8);fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig5left-data',type=Path,default=DATA/'fig5left');p.add_argument('--fig5right-data',type=Path,default=DATA/'fig5right');a=p.parse_args()
    if a.output.exists():p.error('choose a new output path')
    plot(a.fig5left_data,a.fig5right_data,a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
