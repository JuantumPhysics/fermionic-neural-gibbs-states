# Figure 7, left: network depth versus iteration

The plot compares 4×4, spinful N↑=N↓=7, U=6.5 ground-state optimizations with network depths N_L=4, 3, 2 and 1, in that plotting order. The saved configurations use M=1024 and μ=0.95. The N_L=2 run `...3520846` is exactly Fig. 3's μ=0.95 run and its clean data are reused from [`../fig3/energies.csv`](../fig3/README.md).

`additional_energies.csv` contains only `n_layers,iteration,energy` for the other three runs (7,500 unshifted real energy values); each selected run has iterations 0–2499. `metadata.json` maps depths to run IDs and hashes the source configs/logs and plotting script, as well as the Fig. 3 dependencies. Original logs, unrelated observables, checkpoints and timestamps are not included. The separate right panel requires additional elapsed-time values.

The plot applies the arbitrary +12.87 energy shift, then smooths each complete series using a 21-point degree-three Savitzky–Golay filter with SciPy's default edge interpolation before plotting on a logarithmic y axis. No error bars are displayed.

From the release root, with NumPy, SciPy and Matplotlib and the Fig. 3 and Fig. 7-left data folders:

```sh
python analysis/plot_fig7left.py fig7-left.pdf
python analysis/plot_fig7left.py --export-data /tmp/fig7-left-smoothed.csv
```

The optional CSV includes unshifted energy and smoothed shifted values. Output paths must be new.


