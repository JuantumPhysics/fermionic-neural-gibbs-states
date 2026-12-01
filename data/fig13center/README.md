# Figure 13, center: energy difference per site

This panel plots `(E_NQS−E_TPQ)/16` for the 4×4 Hubbard model with N↑=N↓=7, using the Fig. 1C NQS energies and cubic-interpolated TPQ references.

The panel reads [`data/fig1c`](../fig1c/README.md) and the supplementary TPQ interpolation points in [`data/fig13left`](../fig13left/README.md). `metadata.json` records the data dependencies and plot settings.

From the release root, with NumPy, SciPy and Matplotlib:

```sh
python analysis/plot_fig13center.py fig13-center.pdf
python analysis/plot_fig13center.py --export-data /tmp/fig13-center.csv
```

The optional CSV has `U,beta,energy_nqs,energy_tpq,difference_per_site`. Output paths must be new.
