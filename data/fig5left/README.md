# Figure 5, left: sample size versus iteration

This panel plots five 4×4, N↑=N↓=7, U=6.5 ground-state optimization runs at SPRING momentum μ=0.95 and sample counts M=256, 512, 1024, 2048 and 4096. The source run IDs and config/log/plot-script SHA-256 hashes are in `metadata.json`.

`energies.csv` holds only `n_samples,iteration,energy`, with 2,500 real energy estimates for each run, iterations 0–2499. The M=1024, μ=0.95 run is `...3520824`. Raw logs, unrelated observables, checkpoints and wallclock timestamps are not included in this panel's data.

The plot adds an arbitrary 12.87 shift and then smooths the complete series with the 21-point, degree-three Savitzky–Golay filter with SciPy's default edge mode before using a logarithmic y axis. The values stored here are the unshifted estimates; plotted curves are smoothed and do not display error bars. Each full series lies within the plotted iteration range, so no additional off-axis points are needed for filtering.

From the release root, with NumPy, SciPy and Matplotlib:

```sh
python analysis/plot_fig5left.py fig5-left.pdf
python analysis/plot_fig5left.py --export-data /tmp/fig5-left-smoothed.csv
```

The optional export includes both raw energy and smoothed shifted value. Output names must be new.


