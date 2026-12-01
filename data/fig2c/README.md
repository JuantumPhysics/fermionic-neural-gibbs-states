# Figure 2C: radial spin correlations

Fig. 2C uses the same four 8×8, U=4 spin snapshots as Fig. 2B, but plots their connected spin correlations averaged over displacement radius. The clean data are reused from [`../fig2b/correlations.csv`](../fig2b/README.md); there is no duplicate data copy or raw snapshot here. `metadata.json` records the SHA-256 of that file and of the original source notebook, config and snapshots. Beta is the embedded snapshot β, not twice its filename value.

The notebook groups **ordered site pairs**, not merely distinct displacement vectors. `analysis/plot_fig2c.py` reconstructs the same average from Fig. 2B's vector averages, weighting each vector by its pair multiplicity. For each L=8 axis, the signed ±4 half-box tie occurs four times, while other signed displacements occur eight times; the product of the two axis counts is the pair multiplicity. Radii are converted to float32 before grouping, as in the notebook. Zero displacement is excluded. The result has 14 radii for each of four betas.

From the release root, with NumPy and Matplotlib:

```sh
python analysis/plot_fig2c.py fig2c.pdf
python analysis/plot_fig2c.py --export-data /tmp/fig2c-radial.csv
```

The second command is optional and produces a new CSV for inspection; it refuses to overwrite an existing file. Fig. 2B's folder must be retained for this panel.

