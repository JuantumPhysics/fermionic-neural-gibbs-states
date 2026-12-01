#!/usr/bin/env python3
"""Plot Fig. 7-right layer-depth convergence against elapsed time."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse,csv,math
from plot_fig7left import DATA,DEPTHS,derive as derive_left


def derive(fig3,fig7left,fig7right):
    values=derive_left(fig3,fig7left)
    with (fig7right/'elapsed_minutes.csv').open(newline='') as f:times=list(csv.DictReader(f))
    output=[]
    for depth in DEPTHS:
        e=[r for r in values if r[0]==depth];t=[r for r in times if int(r['n_layers'])==depth]
        if len(t)!=2500 or [int(r['iteration']) for r in t]!=[r[1] for r in e]:raise ValueError(f'N_L={depth}: time and energy do not align')
        minutes=[float(r['elapsed_minutes']) for r in t]
        if any(not math.isfinite(v) for v in minutes) or minutes[0]!=0 or any(b<a for a,b in zip(minutes,minutes[1:])):raise ValueError(f'N_L={depth}: invalid elapsed times')
        output.extend((depth,i,m,raw,smoothed) for (_,i,raw,smoothed),m in zip(e,minutes))
    return output


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig3-data',type=Path,default=DATA/'fig3');p.add_argument('--fig7left-data',type=Path,default=DATA/'fig7left');p.add_argument('--fig7right-data',type=Path,default=DATA/'fig7right');a=p.parse_args()
    rows=derive(a.fig3_data,a.fig7left_data,a.fig7right_data)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['n_layers','iteration','elapsed_minutes','energy','smoothed_energy_plus_12_87']);w.writerows(rows)
    print(f'Wrote {len(rows)} walltime values to {a.output}')





def plot(fig3,fig7left,fig7right,output):
    rows=derive(fig3,fig7left,fig7right);fig,ax=plt.subplots(figsize=(8,3),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,n in enumerate(DEPTHS):
        group=[r for r in rows if r[0]==n]
        ax.scatter([r[2] for r in group],[r[4] for r in group],s=1,color=colors[i],label=fr'$N_L={n}$')
    ax.set(yscale='log',xlabel='Elapsed time (mins)',ylabel=r'$\langle\hat H\rangle+12.87$')
    ax.legend(frameon=False,fontsize=8);fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--fig3-data',type=Path,default=DATA/'fig3');p.add_argument('--fig7left-data',type=Path,default=DATA/'fig7left');p.add_argument('--fig7right-data',type=Path,default=DATA/'fig7right');a=p.parse_args()
    if a.output.exists():p.error('choose a new output path')
    plot(a.fig3_data,a.fig7left_data,a.fig7right_data,a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
