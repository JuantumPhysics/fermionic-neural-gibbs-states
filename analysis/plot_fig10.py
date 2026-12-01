#!/usr/bin/env python3
"""Plot Fig. 10 integrated loss (see data/fig10/README.md)."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse,csv,math
import numpy as np

DATA=Path(__file__).resolve().parents[1]/'data'/'fig10'/'inner_losses.csv'
MODELS=('BiViT','No edge embedding')


def derive(path):
    with path.open(newline='') as f:rows=list(csv.DictReader(f))
    out=[]
    for model in MODELS:
        totals={0:0.,1:0.}
        for stage in ('work','cooling'):
            for op in (0,1):
                group=[r for r in rows if r['model']==model and r['stage']==stage and int(r['operator'])==op]
                if not group:raise ValueError(f'{model}/{stage}/{op}: missing losses')
                beta=np.array([float(r['beta']) for r in group]);loss=np.array([float(r['inner_loss']) for r in group]);dt=np.array([float(r['dt_tau']) for r in group])
                if not all(np.isfinite(v).all() for v in (beta,loss,dt)) or np.any(dt<=0) or np.any(np.diff(beta)<=0):raise ValueError(f'{model}/{stage}/{op}: invalid values')
                integrated=np.cumsum(loss*dt)+totals[op];totals[op]=integrated[-1]
                out.extend((model,stage,op,float(b),float(l),float(step),float(y)) for b,l,step,y in zip(beta,loss,dt,integrated))
    return out


def export_data_main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--input',type=Path,default=DATA);a=p.parse_args()
    if a.output.resolve()==a.input.resolve():p.error('output must differ from input')
    rows=derive(a.input)
    with a.output.open('x',newline='') as f:
        w=csv.writer(f);w.writerow(['model','stage','operator','beta','inner_loss','dt_tau','historical_integral']);w.writerows(rows)
    print(f'Wrote {len(rows)} integrated loss points to {a.output}')





def plot(data,output):
    rows=derive(data);fig,ax=plt.subplots(figsize=(4,3),constrained_layout=True);colors=plt.get_cmap('tab20').colors
    for i,model in enumerate(MODELS):
        label=model
        for stage in ('work','cooling'):
            for op in (0,1):
                group=[r for r in rows if r[0]==model and r[1]==stage and r[2]==op]
                ax.scatter([r[3] for r in group],[r[6] for r in group],s=1,color=colors[i],label=label);label=None
    ax.set(xlim=(0,1.5),yscale='log',xlabel=r'$\beta$',ylabel='Integrated infidelity')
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
