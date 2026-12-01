# Figure 7, right: network depth versus elapsed time

This panel plots the same four ground-state energy trajectories as [Fig. 7 left](../fig7left/README.md), against elapsed wallclock time. It reuses the left panel's energies, including the N_L=2 run shared with Fig. 3, and the same arbitrary shift and Savitzky–Golay smoothing. The curves use the depth order 4, 3, 2, 1.

`elapsed_minutes.csv` contains `n_layers,iteration,elapsed_minutes`, with 2,500 rows per run. Each elapsed value is `(logged current_time − the same run's first logged current_time)` in minutes, following the original pandas timestamp conversion and `total_seconds()/60` operation. Time and energy iteration axes are aligned; absolute timestamps and raw logs are not included. Zero marks the first logged observation and need not include job startup or compilation before it. Wallclock times depend on the hardware.

`metadata.json` hashes the original logs and plotting script, along with Fig. 3 and Fig. 7-left data dependencies. All four logged time arrays are finite, aligned and nondecreasing in the available source tree.

From the release root, using NumPy, SciPy and Matplotlib and all three data folders:

```sh
python analysis/plot_fig7right.py fig7-right.pdf
python analysis/plot_fig7right.py --export-data /tmp/fig7-right.csv
```

The optional CSV includes depth, iteration, elapsed minutes, unshifted energy and smoothed shifted value. Output paths must be new.


