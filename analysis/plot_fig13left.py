#!/usr/bin/env python3
"""Plot Fig. 13 left using the manuscript's combined NQS/TPQ uncertainty."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import csv

import numpy as np
from scipy.interpolate import interp1d

ROOT = Path(__file__).resolve().parents[1] / 'data'


if __package__:
    from .plotting import read_csv
else:
    from plotting import read_csv


def tpq_knots(fig1c, supplement, u):
    """Join the released TPQ energies and uncertainties for one interaction."""
    energies = read_csv(fig1c / 'tpq.csv')
    unc = read_csv(supplement / 'tpq_supplement.csv')
    existing = {float(r['beta']): float(r['energy']) for r in energies if int(r['U']) == u}
    knots = sorted([r for r in unc if int(r['U']) == u], key=lambda r: float(r['beta']))
    if len(knots) < 4:
        raise ValueError(f'U={u}: missing interpolation knots')
    kb = np.array([float(r['beta']) for r in knots])
    if np.any(np.diff(kb) <= 0):
        raise ValueError(f'U={u}: duplicate or unsorted TPQ knots')
    ke = []
    for r, beta in zip(knots, kb):
        extra = r['energy_if_not_in_fig1c']
        if beta in existing and not extra:
            ke.append(existing[beta])
        elif beta not in existing and extra:
            ke.append(float(extra))
        else:
            raise ValueError(f'U={u}, beta={beta}: inconsistent Fig. 1C and supplement')
    if not set(existing).issubset(set(kb)):
        raise ValueError(f'U={u}: Fig. 1C TPQ knot missing in supplement')
    return kb, np.asarray(ke), np.array([float(r['sigma_tpq']) for r in knots])


def derive(fig1c, supplement):
    nqs = read_csv(fig1c / 'nqs.csv')
    out = []
    for u in (4, 2, 1):
        samples = [r for r in nqs if int(r['U']) == u and r['stage'] == 'cooling']
        if not samples:
            raise ValueError(f'U={u}: missing samples or interpolation knots')
        betas = np.array([float(r['beta']) for r in samples])
        e_nqs = np.array([float(r['energy']) for r in samples]); s_nqs = np.array([float(r['sigma']) for r in samples])
        kb, ke, ks = tpq_knots(fig1c, supplement, u)
        if any(not np.all(np.isfinite(x)) for x in (betas, e_nqs, s_nqs, kb, ke, ks)) or np.any(s_nqs < 0) or np.any(ks < 0):
            raise ValueError(f'U={u}: invalid data')
        if np.min(betas) < kb[0] or np.max(betas) > kb[-1]:
            raise ValueError(f'U={u}: extrapolation is not allowed')
        e_tpq = interp1d(kb, ke, kind='cubic')(betas)
        s_tpq = interp1d(kb, ks, kind='cubic')(betas)
        if np.any(s_tpq < 0):
            raise ValueError(f'U={u}: interpolated TPQ uncertainty is negative')
        denominator = np.hypot(s_nqs, s_tpq)
        if np.any(denominator == 0):
            raise ValueError(f'U={u}: zero z-score denominator')
        z = (e_nqs - e_tpq) / denominator
        out.extend((u, float(b), float(en), float(sn), float(et), float(st), float(zv))
                   for b,en,sn,et,st,zv in zip(betas,e_nqs,s_nqs,e_tpq,s_tpq,z))
    return out


def export_data_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path, help='new CSV file')
    p.add_argument('--fig1c-data', type=Path, default=ROOT / 'fig1c')
    p.add_argument('--supplement', type=Path, default=ROOT / 'fig13left')
    a = p.parse_args()
    rows = derive(a.fig1c_data, a.supplement)
    with a.output.open('x', newline='') as f:
        w = csv.writer(f); w.writerow(['U', 'beta', 'energy_nqs', 'sigma_nqs', 'energy_tpq', 'sigma_tpq', 'z_combined']); w.writerows(rows)
    print(f'Wrote {len(rows)} z-scores to {a.output}')





def plot(fig1c, supplement, output):
    rows = derive(fig1c, supplement)
    fig, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
    ax.axhline(0, color='black'); ax.fill_between([0,4], -3, 3, color='grey', alpha=.5)
    for u in (4, 2, 1):
        points = [r for r in rows if r[0] == u]
        ax.scatter([r[1] for r in points], [r[6] for r in points], s=1, label=fr'$U={u}$')
    ax.set(xlim=(0,4), ylim=(-3.9559959959823248, 17.075915915628816),
           xlabel=r'$\beta$', ylabel=r'$z_E(\beta)$')
    ax.legend(frameon=False)
    fig.savefig(output); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--fig1c-data', type=Path, default=ROOT / 'fig1c')
    p.add_argument('--supplement', type=Path, default=ROOT / 'fig13left')
    a = p.parse_args()
    if a.output.exists():
        p.error('choose a new output path')
    plot(a.fig1c_data, a.supplement, a.output)


if __name__ == '__main__':
    import sys
    if '--export-data' in sys.argv:
        sys.argv.remove('--export-data')
        export_data_main()
    else:
        main()
