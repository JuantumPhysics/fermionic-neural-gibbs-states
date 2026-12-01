# Figure 8, right: network width versus elapsed time

This panel plots the same three width-24/48/64 ground-state energy trajectories as [Fig. 8 left](../fig8left/README.md) against elapsed wallclock time. It reuses their original energy data and the same arbitrary shift and Savitzky–Golay smoothing. The curves use the width order 24, 48, 64.

`additional_elapsed_minutes.csv` contains only `n_hidden_dim,iteration,elapsed_minutes` for widths 48 and 64 (2,500 values each). Width 24 is exactly the same run as depth 2 in Fig. 7, so its elapsed values are reused from [`../fig7right/elapsed_minutes.csv`](../fig7right/README.md). Fig. 3's energy table and Fig. 8-left's extra energies are also needed to plot this panel. `metadata.json` records all four clean data dependencies and hashes of the original logs and plotting script. No original logs or absolute timestamps are included.

Elapsed minutes are `(logged current_time − the same run's first logged current_time)` using the original pandas `to_datetime` and `total_seconds()/60` operations. The first observation is time zero; job startup and compilation before it need not be included. Wallclock times depend on the hardware. All available time arrays align with their corresponding energy iterations and are nondecreasing.

The width-64 run used 8 attention heads; the width-24 and width-48 runs used 6.

From the release root, with NumPy, SciPy and Matplotlib and the four data folders:

```sh
python analysis/plot_fig8right.py fig8-right.pdf
python analysis/plot_fig8right.py --export-data /tmp/fig8-right.csv
```

The optional CSV includes width, iteration, elapsed minutes, unshifted energy and smoothed shifted energy. Output paths must be new.


