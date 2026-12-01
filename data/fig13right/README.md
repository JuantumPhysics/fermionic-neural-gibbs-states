# Figure 13, right: relative energy difference

This panel plots `(E_NQS−E_TPQ)/(E_TPQ−E0)` for the 4×4 Hubbard model with N↑=N↓=7 and U=1, 2 and 4. Energies are total energies; the ratio is dimensionless. The TPQ references are cubic-interpolated.

The panel reads the NQS, TPQ and ground-state data from [`data/fig1c`](../fig1c/README.md) and supplementary TPQ interpolation points from [`data/fig13left`](../fig13left/README.md). Ground-state momentum-sector metadata are recorded in `ground_state.csv`. `metadata.json` records the data dependencies and plot settings.

From the release root, with NumPy, SciPy and Matplotlib:

```sh
python analysis/plot_fig13right.py fig13-right.pdf
python analysis/plot_fig13right.py --export-data /tmp/fig13-right.csv
```

Output paths must be new.
