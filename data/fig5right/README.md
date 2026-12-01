# Figure 5, right: sample size versus elapsed time

This panel plots the same five ground-state energy trajectories as [Fig. 5 left](../fig5left/README.md), against elapsed wallclock time. It reuses that folder's unshifted energies and applies the same original shift and Savitzky–Golay smoothing. Only the additional time coordinates are included here.

`elapsed_minutes.csv` contains `n_samples,iteration,elapsed_minutes`, with 2,500 rows per run. Each value is `(logged current_time − the same run's first logged current_time)` in minutes, using `pandas.to_datetime` and `Timedelta.total_seconds()/60`. Times are aligned with energy iterations; absolute timestamps and raw logs are not included. Zero is the first recorded time, so this axis does not necessarily include job startup or compilation before the first logged observation. Wallclock times depend on the hardware.

The plotted series are labeled by their recorded sample counts. No error bars are plotted.

`metadata.json` hashes the five original logs and plotting script as well as the two Fig. 5-left dependencies. All five logged time series are finite, aligned with iterations and nondecreasing on the available tree.

From the release root, with NumPy, SciPy and Matplotlib and both Fig. 5 data folders:

```sh
python analysis/plot_fig5right.py fig5-right.pdf
python analysis/plot_fig5right.py --export-data /tmp/fig5-right.csv
```

The optional CSV contains sample size, iteration, elapsed minutes, raw energy and smoothed shifted energy. Output paths must be new.


