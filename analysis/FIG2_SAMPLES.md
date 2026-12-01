# Fig. 2B–E: spin correlations from snapshots

`fig2_spin_samples.py` analyzes explicitly supplied thermofield snapshots and writes four plots and derived NumPy arrays. The raw snapshots are not included in this release; clean plotted values and panel-specific scripts are in `data/fig2b` through `data/fig2e`.

Use the tested JAX/NetKet CPU environment from the main README. For example, after placing the four snapshots in a directory of your choice:

Choose an output directory without files from a previous analysis; the script refuses to overwrite its plots or derived arrays.

```bash
python analysis/fig2_spin_samples.py \
  --normalization factor4 --output-dir /tmp/fig2-spin \
  /path/to/samples_t0.50000.npz /path/to/samples_t1.00000.npz \
  /path/to/samples_t2.00000.npz /path/to/samples_t3.00000.npz
```

The example defaults to an 8×8 square lattice; `--L` accepts another even square lattice size. The `--normalization` argument is required:

- `factor4`: four times the Fourier transform of the connected Sᶻ correlation.
- `unscaled`: omits the factor of four. Correlation values in Fig. 2B/C are unchanged.

Each input NPZ must contain `samples` with shape `(number of samples, 4*L*L)`, binary occupations ordered as physical spin-up sites, physical spin-down sites, then the auxiliary sites, and a scalar `beta`. The site ordering must be the same as `nk.graph.Grid((L,L), pbc=True).positions`. Sample files may also contain `log_value`, which is not needed for these diagonal observables. The snapshot filename's `t` field is already the saved β in these files: use the embedded `beta`, not twice the filename value. The script checks array shape and binary occupations but cannot establish the physical meaning or ordering of an arbitrary input file.

For new runs, `thermal.n_samples_dump` must be zero or a positive multiple of the current state's sample count. With periodic dumping enabled, the work and cooling stages share `samples/`: the repeated beta at their boundary can overwrite a file, with a warning. Work-stage snapshots must not automatically be interpreted as equilibrium cooling snapshots. The physical-state dump with beta=-1 is not a doubled thermofield snapshot and is not a valid input to this script.

The calculation forms the connected site-resolved covariance, groups minimal-image displacements (using the minimal-image convention) for the vector and radial plots, and uses the Fourier transform of that covariance for the structure-factor maps and Γ–X–M–Γ path. It excludes zero displacement from the real-space plots. It does not estimate Monte Carlo uncertainty or between-run variation, and it does not calculate dQMC references or the Fig. 2A energy panel.

The packaged Fig. 2 data are derived from U=4, N↑=N↓=26 snapshots from `tf_L8x8_N26x26_V0.0x4.0_s1_1709788`, at β=0.5, 1, 2 and 3, with 32,768 samples each. The original snapshots are not included.
