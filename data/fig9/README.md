# Figure 9: orbital MLP width versus iteration

This panel compares 4×4, spinful N↑=N↓=7, U=6.5 ground-state optimization runs with orbital-network hidden widths d_h=8, 24 and 48. The saved model field is `n_per_orb`, distinct from the BiViT `n_hidden_dim` varied in Fig. 8. The d_h=24 run `...3520846` is the exact Fig. 3 μ=0.95 trajectory and its clean energies are reused from [`../fig3/energies.csv`](../fig3/README.md).

The saved `vmc.solver` values for orbital widths 8, 24 and 48 are `lu`, `null` and `null`, respectively.

`additional_energies.csv` contains `n_per_orb,iteration,energy` for the d_h=8 and 48 runs (5,000 unshifted energy estimates). All three source logs contain exactly iterations 0–2499. `metadata.json` maps selected run IDs to widths and saved solver settings and hashes the source configs/logs, and Fig. 3 dependencies. Original logs and unrelated observables are not copied.

The plot adds the arbitrary +12.87 energy offset and applies a 21-point degree-three Savitzky–Golay filter with SciPy's default edge interpolation to each full series before displaying a log y axis. No error bars or variation between runs are shown.

From the release root, with NumPy, SciPy and Matplotlib and both Fig. 3 and Fig. 9 data folders:

```sh
python analysis/plot_fig9.py fig9.pdf
python analysis/plot_fig9.py --export-data /tmp/fig9-smoothed.csv
```

The optional CSV includes raw selected energy and smoothed shifted energy. Output paths must be new. The plot retains source curve order, labels and logarithmic scale with clean styling.


