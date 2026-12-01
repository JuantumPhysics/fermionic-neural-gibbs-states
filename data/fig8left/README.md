# Figure 8, left: network width versus iteration

The plot compares 4×4, spinful N↑=N↓=7, U=6.5 ground-state optimizations with BiViT hidden dimensions N_h=24, 48 and 64, in that order. The width-24 source run `...3520846` is exactly Fig. 3's μ=0.95 trajectory and is reused from [`../fig3/energies.csv`](../fig3/README.md). Saved configs use M=1024, μ=0.95 and two network layers.

The saved configurations use 6, 6 and 8 attention heads for widths 24, 48 and 64, respectively.

`additional_energies.csv` contains `n_hidden_dim,iteration,energy` for the other two runs (5,000 unshifted real energy estimates); every selected run has iterations 0–2499. `metadata.json` records run IDs, width/head settings and source config/log/plot hashes, plus hashes for the Fig. 3 dependencies. Raw logs, unrelated observables, checkpoints and timestamps are not copied. Fig. 8 right needs an elapsed-time supplement.

The plotting script adds the arbitrary +12.87 energy shift and smooths each complete series using a 21-point degree-three Savitzky–Golay filter, SciPy default edge interpolation, before using a logarithmic y axis. No error bars show between-trajectory variation.

From the release root, using NumPy, SciPy and Matplotlib and both Fig. 3 and Fig. 8-left data folders:

```sh
python analysis/plot_fig8left.py fig8-left.pdf
python analysis/plot_fig8left.py --export-data /tmp/fig8-left-smoothed.csv
```

The optional CSV contains unshifted energies and smoothed shifted values. Output paths must be new. The curve order, labels and logarithmic scale are preserved with clean styling.


