# Figure 2B: connected spin correlations versus displacement

This folder contains only the values drawn in Fig. 2B: connected spin-spin correlations at β=0.5, 1, 2 and 3 for the 8×8, U=4, t=1, N↑=N↓=26 NQS run `tf_L8x8_N26x26_V0.0x4.0_s1_1709788`.

`correlations.csv` contains `beta,dx,dy,connected_correlation`. It has 80 nonzero displacement vectors per beta, 320 rows in total. The estimator uses Sᶻ=(n↑−n↓)/2, computes the connected covariance from 32,768 stored samples per beta, then averages each displacement using the notebook's periodic minimal-image tie rule. Self-correlation at d=(0,0) is excluded exactly as in the original panel. The even-L tie convention can represent the half-box displacement using both signs; these are retained separately as the notebook did. The stored `beta` is the embedded snapshot value, not twice its filename; tiny floating-point differences from the rounded displayed labels are preserved. No uncertainty estimate is included or inferred.

`metadata.json` gives snapshot and config SHA-256 hashes, sample counts and the notebook checksum. It records original input paths for provenance; the raw snapshots and `log_value` arrays are not included.

From the release root, with NumPy and Matplotlib, plot using only the clean values:

```sh
python analysis/plot_fig2b.py fig2b.pdf
```

The plot retains the notebook's red/blue alpha color map, plus/minus signs, constant bubble size and common symmetric color scale. Choose a new output name; existing files are not overwritten.


