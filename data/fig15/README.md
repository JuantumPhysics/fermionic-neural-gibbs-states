# Figure 15: NQS–dQMC energy differences

This panel plots `(E_NQS−E_dQMC)/64` for the four 8×8 Hubbard trajectories of Fig. 2A, with U=2 and N↑=N↓=26 or 28, U=4 and N↑=N↓=26, and U=6.5 and N↑=N↓=26. The NQS error bar is `sigma_NQS/64` only; it does not include dQMC uncertainty or variability between NQS optimization trajectories. NQS is fixed-particle-number and the dQMC reference is grand canonical at tuned mean density, so ensemble effects remain part of the comparison.

The panel reuses `data/fig2a/nqs.csv` and `data/fig2a/dqmc.csv` for NQS points and dQMC inputs at β≤3. The original Fig. 15 block first **averages all distinct dQMC runs at the same beta**, then fits a global cubic interpolator using the full available reference series, including off-panel β>3. `dqmc_tail.csv` holds only those additional grouped knots: `U,n_per_spin,beta,energy_mean,n_runs` (27 rows). The β=3.25 knot includes every original run at that beta, not just the one off-panel point retained for Fig. 2A's line clipping. The derivation excludes Fig. 2A's >3 line-clipping point before adding these grouped knots, avoiding double counting. `metadata.json` hashes the 2A dependencies and all original raw statistics used to form the tail, but those raw files are not bundled.

From the release root, with NumPy, pandas, SciPy and Matplotlib:

```sh
python analysis/plot_fig15.py fig15.pdf
python analysis/plot_fig15.py --export-data /tmp/fig15-comparison.csv
```

The optional CSV includes original NQS energy and sigma, cubic-interpolated dQMC energy, difference per site and NQS-only error per site. Both require new output paths and both data folders. The interpolation is evaluated within the supplied dQMC range.


