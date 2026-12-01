# Figure 6: burn-in sensitivity

This panel compares the ground-state energy convergence for three 4×4, spinful N↑=N↓=7, U=6.5 runs at μ=0.95 and M=1024. Their saved configurations set `model.n_discard` to 1, 4 and 16, labeled 1B, 4B and 16B. The 4B source run is exactly the same `...3520846` trajectory as Fig. 3's μ=0.95 curve and is reused from [`../fig3/energies.csv`](../fig3/README.md).

`additional_energies.csv` contains only `burn_in_B,iteration,energy` for the 1B and 16B source runs, 2,500 unshifted real energy estimates each. All three selected runs contain exactly iterations 0–2499. `metadata.json` records the selected run names, original config/log/plot-script hashes, and hashes of the reused Fig. 3 files. Raw logs and unrelated observables are not included.

The plotting script adds the arbitrary 12.87 shift and smooths each complete energy series using a 21-point degree-three Savitzky–Golay filter with SciPy's default edge interpolation, before plotting on a logarithmic y axis. No plotted error bars quantify run-to-run variation.

From the release root, with NumPy, SciPy and Matplotlib and both Fig. 3 and Fig. 6 data folders:

```sh
python analysis/plot_fig6.py fig6.pdf
python analysis/plot_fig6.py --export-data /tmp/fig6-smoothed.csv
```

The optional CSV includes the unshifted energy and smoothed shifted value. Output paths must be new.


