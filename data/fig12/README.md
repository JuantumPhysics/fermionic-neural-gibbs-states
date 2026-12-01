# Figure 12: 8×8 ground-state hyperparameter comparison

This panel compares seven spinful 8×8, N↑=N↓=26, U=6.5 ground-state optimization runs selected by `plot_bm_paper3.py` lines 1059–1127. The legend shows their recorded sample count N_s, network depth N_L, BiViT hidden dimension N_h and head count N_H; `metadata.json` maps each curve to its original run ID, records the saved model and chunk settings and hashes the source configs, logs and plot script.

`energies.csv` contains `run_id,iteration,energy`, 5,000 unshifted real energy estimates per run (35,000 rows). All source logs contain iterations 0–4999; the complete filter input is included. The iteration axis is autoscaled. Original logs, unrelated observables and checkpoints are not copied.

The plot adds the stated arbitrary +58.90 offset, then applies a 21-point degree-three Savitzky–Golay filter with SciPy's default edge interpolation to each full series. It displays the filtered values on a logarithmic y axis. The unshifted series are provided in the data table.

The saved model names and chunk settings are recorded in `metadata.json`.

From the release root, with NumPy, SciPy and Matplotlib:

```sh
python analysis/plot_fig12.py fig12.pdf
python analysis/plot_fig12.py --export-data /tmp/fig12-smoothed.csv
```

The optional CSV includes unshifted energy and smoothed shifted value, **including nonpositive values**. Both commands require new output paths.
