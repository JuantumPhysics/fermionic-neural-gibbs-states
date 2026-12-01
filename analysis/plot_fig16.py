#!/usr/bin/env python3
"""Plot Fig. 16 from bundled individual dQMC average-sign estimates."""
import argparse
import csv
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA=Path(__file__).resolve().parents[1]/'data'/'fig16'/'sign.csv'


def plot(data,output):
    with data.open(newline='') as f:rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(4,3),constrained_layout=True)
    for u,color in ((4.,'tab:green'),(6.5,'tab:red')):
        points=[r for r in rows if float(r['U'])==u]
        if not points:raise ValueError(f'No sign points for U={u}')
        b=[float(r['beta']) for r in points];s=[float(r['average_sign']) for r in points];e=[float(r['sign_std']) for r in points]
        if not all(math.isfinite(x) for x in b+s+e) or any(x<0 for x in e):raise ValueError('invalid sign data')
        ax.errorbar(b,s,yerr=e,fmt='o',linestyle='none',markersize=3,capsize=2,color=color,
                    label=fr'$U={u:g},\ \delta=18.8\%$')
    ax.axhline(1,color='grey',linestyle='--',linewidth=.8)
    ax.set(xlim=(0,3),ylim=(-.05,1.05),xlabel=r'$\beta$',ylabel=r'$\langle\mathrm{sign}\rangle$')
    ax.legend(frameon=False,fontsize=9,loc='lower left');fig.savefig(output);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--input',type=Path,default=DATA);a=p.parse_args()
    if a.output.exists() or a.output.resolve()==a.input.resolve():p.error('choose a new output path different from input')
    plot(a.input,a.output)


if __name__=='__main__':main()
