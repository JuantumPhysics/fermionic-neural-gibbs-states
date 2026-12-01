# Figure 4: momentum and sample size

This figure compares six 4×4, spinful N↑=N↓=7, U=6.5 ground-state optimization trajectories. The first three are μ=0.95, 0.8 and 0.6 at M=1024; their clean energy data are reused from [`../fig3/energies.csv`](../fig3/README.md). The final three have μ=0 and M=1024, 2048 and 4096; their 7,500 energy values are in `additional_energies.csv`, which contains only `n_samples,iteration,energy`.

The μ=0, M=1024 trajectory is `gs_L4x4_N7x7_V6.5_s1_3536641`. `metadata.json` maps all six curves to the selected run names and records hashes of their source logs/configs, and the reused Fig. 3 files. Raw source logs and unrelated observables are not included.

All six logs run through iterations 0–2499, so the full series needed for smoothing is in the visible iteration range. Like Fig. 3, the plot adds the arbitrary 12.87 energy shift and applies a Savitzky–Golay filter (21 iterations, cubic polynomial, SciPy default edge interpolation) to each full series before using a logarithmic y axis. The original unshifted measured energies are retained in the clean files; the plotted points are smoothed values, not independent raw measurements. No error bars are displayed.

From the release root, with NumPy, SciPy and Matplotlib and both data folders:

```sh
python analysis/plot_fig4.py fig4.pdf
python analysis/plot_fig4.py --export-data /tmp/fig4-smoothed.csv
```

The optional CSV contains both unshifted and smoothed shifted energies. Output paths must be new.


