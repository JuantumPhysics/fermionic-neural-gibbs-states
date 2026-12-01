# Figure 3: SPRING momentum convergence

The panel compares ground-state optimization at five momentum factors μ=0.95, 0.9, 0.8, 0.6 and 0.0 for the spinful 4×4, N↑=N↓=7 Hubbard model at U=6.5. The five specific runs and their source hashes are in `metadata.json`. The available `plot_bm_paper3.py` block at lines 657–711 selects them; each run's saved configuration supplies the legend value.

`energies.csv` contains only `momentum,iteration,energy`: the measured real energy means needed for the plot. Each of the five complete runs contains exactly iterations 0–2499 (12,500 rows total); no off-axis samples are needed to reproduce smoothing. The original logs, other observables and raw checkpoints are not included. The horizontal axis is **optimization iteration**, not elapsed time or inverse temperature.

The plotting script adds the arbitrary 12.87 shift, then applies SciPy's Savitzky–Golay filter with window length 21, polynomial degree 3 and default `mode='interp'` to the complete series, before displaying it on a logarithmic vertical axis. The plotted values are therefore smoothed: they are not raw individual energy estimates. The shift is a plotting offset, not a claimed exact ground-state energy. The data are retained unshifted so readers can inspect them independently.

From the release root, with NumPy, SciPy and Matplotlib:

```sh
python analysis/plot_fig3.py fig3.pdf
python analysis/plot_fig3.py --export-data /tmp/fig3-smoothed.csv
```

The optional derived CSV contains both unshifted energy and smoothed shifted values. Output paths must be new.  There are no error bars in the original panel.


