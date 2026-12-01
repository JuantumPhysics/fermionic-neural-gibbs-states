# Figure 1B: spinless t–V energies

The data describe a 4×4 spinless model with N=7, t=1 and V=6.5. The figure shows NQS work-operator and cooling stages, the exact energy, a TPQ band and reference energy lines. The TPQ band represents a weighted sample spread.

- `nqs.csv`: `stage,beta,energy,sigma`, with beta equal to `2*t.value`, total energy and Monte Carlo sampling uncertainty.
- `exact.csv`: beta and exact total energy.
- `tpq.csv`: beta, norm-weighted energy, weighted sample spread and the number of contributing random vectors.
- `metadata.json`: energy reference values and plot settings.

From the release root, with NumPy and Matplotlib:

```sh
python analysis/plot_fig1b.py fig1b.pdf
```

The plot accepts the optional `--shift-infinity` flag to display E∞−E₀ as the infinite-temperature reference. Use a new output path.
