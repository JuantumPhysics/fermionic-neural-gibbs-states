# Figure 13, left: energy z-scores

This panel uses the Fig. 1C NQS cooling trajectories and TPQ references for the 4×4 Hubbard model with N↑=N↓=7, t=1 and U=1, 2 and 4. The plotted quantity is

`z = (E_NQS − E_TPQ) / hypot(sigma_NQS, sigma_TPQ)`.

The gray region is |z|≤3. `sigma_NQS` is the Monte Carlo sampling standard error of a single trajectory; `sigma_TPQ` is the TPQ reference uncertainty. TPQ energies and uncertainties are interpolated with cubic splines.

The panel reads [`../fig1c/nqs.csv` and `../fig1c/tpq.csv`](../fig1c/README.md). `tpq_supplement.csv` supplies `U,beta,sigma_tpq,energy_if_not_in_fig1c`, including the additional interpolation points needed for the reference curves. `metadata.json` records data dependencies and plot settings.

From the release root, with NumPy, SciPy and Matplotlib:

```sh
python analysis/plot_fig13left.py fig13-left.pdf
# Optionally export the calculated values:
python analysis/plot_fig13left.py --export-data /tmp/fig13-left.csv
```

Keep both `data/fig1c` and `data/fig13left`. Output paths must be new.
