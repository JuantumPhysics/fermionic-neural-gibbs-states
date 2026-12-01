# Figure 11: learning-rate convergence

This panel compares 4×4, spinful N↑=N↓=7, U=6.5 ground-state optimization runs with learning rates η=0.01, 0.02, 0.002 and 0.005 in the plot order. The η=0.01 run `...3520846` is the Fig. 3 μ=0.95 trajectory, with energies reused from [`../fig3/energies.csv`](../fig3/README.md). The four saved configurations differ in `vmc.lr`.

`additional_energies.csv` contains `learning_rate,iteration,energy` for the three other runs, 7,500 unshifted real energy values. Every source series contains iterations 0–2499. `metadata.json` maps selected run IDs to rates and hashes all source configs/logs, and Fig. 3 dependencies. Raw logs, unrelated observables and checkpoints are not copied.

The plot adds the arbitrary +12.87 offset, applies a 21-point degree-three Savitzky–Golay filter with SciPy's default edge interpolation to each entire series, and uses a log y axis. No error bars or run-to-run variation are shown.

From the release root, with NumPy, SciPy and Matplotlib and the Fig. 3 and Fig. 11 data folders:

```sh
python analysis/plot_fig11.py fig11.pdf
python analysis/plot_fig11.py --export-data /tmp/fig11-smoothed.csv
```

The optional CSV includes unshifted energy and smoothed shifted value. Output paths must be new. The plot preserves curve order, labels, scale and range with clean styling.


