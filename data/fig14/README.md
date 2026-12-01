# Figure 14: doublon density

This folder contains the plotted values for the 4×4 N↑=N↓=7 Hubbard runs at U=1, 2 and 4. It uses the NQS cooling runs and TPQ references in Fig. 1C/13. It plots NQS points and cubic-interpolated TPQ lines for β=0–4. No error bars are drawn.

**Estimator convention:** NQS values are the local doublon observable n₁₁↑n₁₁↓ at one lattice site; TPQ values are spatial averages. The optional spatial-average panel uses all 16 logged NQS sites.

Files:

- `nqs_site11.csv`: `U,beta,doublon_site11`, the site-11 measurement at the NQS cooling points. There are 381 points per U, with beta from `2*t.value`; original order and β boundary values are preserved.
- `tpq_doublon.csv`: `U,beta,doublon_spatial_average`, all 25 reference spline knots per U. The spline uses the full TPQ series, including knots above the β=4 plot boundary. Raw log contents and other TPQ observables are not included.
- `metadata.json`: hashes and paths of the three source NQS logs, three TPQ reference CSVs, observable definition, plus relevant Fig. 1C and Fig. 13-left data dependencies. Paths are provenance; the standalone plot only reads this folder.
- `nqs_spatial.csv` and `spatial_metadata.json`: an explicitly labeled alternative calculated by averaging the 16 logged site means at each aligned β, with source log hashes. This reproduces the spatial average of those recorded means, not a new simulation. It supplies no error bar: the separate site means do not contain the site-to-site covariance needed to calculate the uncertainty of the average.

From the release root, with NumPy, SciPy and Matplotlib:

```sh
python analysis/plot_fig14.py fig14.pdf
python analysis/plot_fig14_spatial.py fig14-spatial-alternative.pdf
python analysis/plot_fig14.py --export-data /tmp/fig14-comparison.csv
```

The optional CSV includes the local NQS measurement and the interpolated spatially averaged TPQ reference at each beta. Both commands require new output paths. The script rejects extrapolation; all actual NQS beta values lie within the TPQ knot range.

The default panel uses the single-site NQS estimator. The optional spatial-average panel uses all 16 logged NQS sites.

