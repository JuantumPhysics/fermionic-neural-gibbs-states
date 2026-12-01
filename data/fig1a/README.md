# Figure 1A: spinless t–V energies

The data describe a 4×4 spinless model with N=8, t=1 and V=1. The NQS trajectories use β₀=0.25, 0.5 and 1.0. The plot shows work-operator and cooling stages and the exact canonical energy.

- `nqs.csv`: `run,beta0,stage,beta,energy,sigma`, with total energy and Monte Carlo sampling uncertainty. Beta is `2*t.value`; both stages are included at their boundary.
- `exact.csv`: beta and exact total energy.
- `metadata.json`: ground-state energy and plot settings.

The plot displays energy relative to the ground-state energy. From the release root, using NumPy and Matplotlib:

```sh
python analysis/plot_fig1a.py fig1a.pdf
```
