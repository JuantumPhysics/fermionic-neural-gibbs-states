# Figure 2E: structure factor along Γ–X–M–Γ

The Fig. 2E path uses the same four β values and momentum-grid data as Fig. 2D. The clean numerical values are reused from [`../fig2d/structure_factor.csv`](../fig2d/README.md): no duplicate grid or raw snapshots are included. `metadata.json` records the SHA-256 of that table and original source snapshot, config and notebook hashes.

The momentum path contains 13 points: (0,0)→(4,0)→(4,4)→(0,0) in integer q indices, dropping duplicate X and M but retaining Γ at both ends. Momentum components are 2π times the index divided by 8. The x coordinate is cumulative Euclidean distance along the path. The four curves correspond to β=0.5, 1, 2 and 3; they are computed from 32,768 samples each, with no correlator uncertainty shown.

The default structure-factor normalization is four times the Fourier transform of the connected Sᶻ correlation, with Sᶻ=(n↑−n↓)/2. The optional `unscaled` setting omits this factor.

From the release root, with NumPy and Matplotlib and the Fig. 2D data folder:

```sh
python analysis/plot_fig2e.py fig2e.pdf
python analysis/plot_fig2e.py fig2e-unscaled.pdf --normalization unscaled
python analysis/plot_fig2e.py --export-data /tmp/fig2e-path.csv --normalization factor4
```

The third command is an optional clean CSV export with beta, integer q indices, cumulative distance and selected structure factor. Plotting and exporting refuse to overwrite existing files. 

