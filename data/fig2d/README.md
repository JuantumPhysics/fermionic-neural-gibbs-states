# Figure 2D: spin structure-factor maps

This folder holds only the 256 plotted momentum values (four betas × 8×8 q points) for the 8×8 U=4, t=1, N↑=N↓=26 run `tf_L8x8_N26x26_V0.0x4.0_s1_1709788`. The same snapshots supply Fig. 2B/C. Raw snapshots, neural parameters and unrelated observables are not included. Each snapshot has 32,768 samples. Their hashes, the saved configuration hash and original notebook checksum are in `metadata.json`.

The default structure-factor normalization is four times the Fourier transform of the connected Sᶻ correlation, with Sᶻ=(n↑−n↓)/2. The optional `unscaled` setting omits this factor.

`structure_factor.csv` contains `beta,qx_index,qy_index,historical_structure_factor`. The q components are `2π*index/8` and cover indices 0–7. Values include the on-site contribution and the same near-zero floating-point values as the notebook computation; they are the factor-four values. Stored beta is the embedded value from each snapshot; it is not twice the filename. No uncertainties or multiple-run variation are inferred.

From the release root, using NumPy and Matplotlib:

```sh
# Plot the Fig. 2D data:
python analysis/plot_fig2d.py fig2d.pdf
# Plot the unscaled Fourier transform:
python analysis/plot_fig2d.py fig2d-unscaled.pdf --normalization unscaled
```

Both use a common color scale across the four betas. Neither changes the stored values. The output path must be new.


