# Figure 1C: spinful Hubbard energies

The data describe the 4×4 Hubbard model with N↑=N↓=7, t=1, V=0 and U=1, 2 and 4. Energies are total energies. The figure shows NQS work-operator and cooling stages, TPQ references and ground-state energies.

- `nqs.csv`: `U,run,stage,beta,energy,sigma`. Beta is `2*t.value`; sigma is the Monte Carlo sampling uncertainty.
- `tpq.csv`: `U,beta,energy` for the TPQ reference curves.
- `ground_state.csv`: reference energies and momentum-sector metadata.
- `metadata.json`: plot settings and source information.

From the release root, with NumPy and Matplotlib:

```sh
python analysis/plot_fig1c.py fig1c.pdf
```

Figure 13 uses these NQS and TPQ energies together with additional TPQ uncertainty and interpolation data in `data/fig13left`.
