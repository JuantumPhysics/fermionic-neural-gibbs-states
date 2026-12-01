# Figure 2A: 8×8 Hubbard energies

The data describe an 8×8 Hubbard model with t=1: U=2 with 26 and 28 particles per spin, and U=4 and 6.5 with 26 particles per spin. The figure shows NQS work-operator and cooling stages and dQMC reference energies. Energies are total energies. NQS runs use fixed particle number; dQMC uses a grand-canonical ensemble with a tuned mean density.

- `nqs.csv`: `U,n_per_spin,run,stage,beta,energy,sigma`. Beta is `2*t.value` and sigma is the Monte Carlo sampling uncertainty.
- `dqmc.csv`: `U,n_per_spin,beta,energy,source`. Repeated β values can represent separate simulations; the table gives the plotting order.
- `metadata.json`: plot settings and source information.

From the release root, with NumPy and Matplotlib:

```sh
python analysis/plot_fig2a.py fig2a.pdf
```
