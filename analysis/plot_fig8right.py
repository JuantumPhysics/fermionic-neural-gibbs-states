#!/usr/bin/env python3
"""Plot Fig. 8-right network-width convergence against elapsed time."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse,csv,math
from plot_fig8left import DATA,WIDTHS,derive as derive_left


def derive(fig3,fig8left,fig7right,fig8right):
    values=derive_left(fig3,fig8left)
    with (fig7right/'elapsed_minutes.csv').open(newline='') as f:shared=list(csv.DictReader(f))
    with (fig8right/'additional_elapsed_minutes.csv').open(newline='') as f:extra=list(csv.DictReader(f))
    output=[]
    for width in WIDTHS:
        e=[r for r in values if r[0]==width]
        t=[r for r in shared if int(r['n_layers'])==2] if width==24 else [r for r in extra if int(r['n_hidden_dim'])==width]
        if len(t)!=2500 or [int(r['iteration']) for r in t]!=[r[1] for r in e]:raise ValueError(f'width={width}: time and energy do not align')
        minutes=[float(r['elapsed_minutes']) for r in t]
        if any(not math.isfinite(v) for v in minutes) or minutes[0]!=0 or any(b<a for a,b in zip(minutes,minutes[1:])):raise ValueError(f'width={width}: invalid elapsed times')
        output.extend((width,i,m,raw,smoothed) for (_,i,raw,smoothed),m in zip(e,minutes))
    return output


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig3-data',type=Path,default=DATA/'fig3');p.add_argument('--fig8left-data',type=Path,default=DATA/'fig8left');p.add_argument('--fig7right-data',type=Path,default=DATA/'fig7right');p.add_argument('--fig8right-data',type=Path,default=DATA/'fig8right');a=p.parse_args()
    rows=derive(a.fig3_data,a.fig8left_data,a.fig7right_data,a.fig8right_data)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['n_hidden_dim','iteration','elapsed_minutes','energy','smoothed_energy_plus_12_87']);w.writerows(rows)
    print(f'Wrote {len(rows)} walltime values to {a.output}')





def plot(fig3,fig8left,fig7right,fig8right,output):
    rows=derive(fig3,fig8left,fig7right,fig8right);fig,ax=plt.subplots(figsize=(8,3),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,n in enumerate(WIDTHS):
        group=[r for r in rows if r[0]==n]
        ax.scatter([r[2] for r in group],[r[4] for r in group],s=1,color=colors[i],label=fr'$N_h={n}$')
    ax.set(yscale='log',xlabel='Elapsed time (mins)',ylabel=r'$\langle\hat H\rangle+12.87$')
    ax.legend(frameon=False,fontsize=8);fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig3-data',type=Path,default=DATA/'fig3');p.add_argument('--fig8left-data',type=Path,default=DATA/'fig8left');p.add_argument('--fig7right-data',type=Path,default=DATA/'fig7right');p.add_argument('--fig8right-data',type=Path,default=DATA/'fig8right');a=p.parse_args()
    if a.output.exists():p.error('choose a new output path')
    plot(a.fig3_data,a.fig8left_data,a.fig7right_data,a.fig8right_data,a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
