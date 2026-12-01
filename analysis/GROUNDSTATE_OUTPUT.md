# NQS ground-state optimization output

`groundstate-main.py` writes `runs/groundstate/<experiment>/gs_doubled.log`.
It records estimates during optimization; its horizontal axis is **optimization
iteration**, not inverse temperature. To export one log and optionally plot it
without changing the log, from the package directory run:

```bash
python analysis/export_groundstate.py runs/groundstate/EXPERIMENT/gs_doubled.log groundstate.csv --plot groundstate.png
```

Choose output names that do not already exist. CSV columns are `iteration`,
`energy_real`, `energy_imag`, and `sigma`, copied from the logged `Energy`
mean and uncertainty. Missing imaginary parts or uncertainties are empty.
The plot shows uncertainty bars only where a finite nonnegative sigma is
available. Repeated iterations are preserved and reported, since they can
represent a restart boundary; this exporter does not decide which to discard.
Explicit iteration axes must match, or conversion fails. Both component-level
NetKet `iters`/`value` nesting and observable-level iteration arrays are
supported. This script does not read checkpoint parameter files or modify raw
data. Save the original log and its `config.yaml` for scientific provenance.

This is an **NQS variational optimization trajectory**, not the exact or QuSpin
ground-state reference `E0` expected by `fig13_energy_diagnostics.py`. Even its
lowest measured value can be affected by Monte Carlo uncertainty and incomplete
optimization. For the separate reference calculation and format, see
[`../tpq/README.md`](../tpq/README.md).


