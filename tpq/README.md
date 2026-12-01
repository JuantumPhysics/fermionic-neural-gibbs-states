# Spinful Hubbard reference calculations

These scripts use QuSpin, NumPy and joblib in a separate environment from the JAX/NetKet environment. On Apple Silicon macOS, a fresh Python 3.11.18 environment with QuSpin 1.0.1, NumPy 2.4.6, SciPy 1.17.1 and joblib 1.6.0 completed both short commands below. `requirements-macos-cpu.txt` records the tested macOS environment, including transitive dependencies. `gs.py` computes a ground-state reference by sparse diagonalization; `tpq_hubbard_quspin.py` uses random vectors and finite-temperature Lanczos (FTLM by default, optionally LTLM). They are spinful Hubbard references, not the spinless t–V or dQMC reference pipelines.

To recreate that macOS environment and run a small test from the release directory:

```bash
python3.11 -m venv .venv-tpq
source .venv-tpq/bin/activate
python -m pip install -r tpq/requirements-macos-cpu.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tpq/gs.py --Lx 2 --Ly 2 --Nup 1 --Ndn 1 --U 4 --outfile /tmp/hubbard_gs
python tpq/tpq_hubbard_quspin.py --Lx 2 --Ly 2 --Nup 1 --Ndn 1 --U 4 \
  --betas 0.1,0.2 --n_rand 4 --m 8 --bootstrap 20 \
  --seed 1234 --bootstrap-seed 5678 --n_jobs 0 --outfile /tmp/hubbard_tpq
```

These commands completed on the tested Mac and provide illustrative smoke tests. Both reference scripts count forward periodic bonds in each direction; when a lattice dimension is 2 the opposite bonds coincide and are counted twice. NetKet uses a different small-lattice convention, so do not compare these 2×2 results without matching Hamiltonians. An L=4 example uses `--U 1 --Lx 4 --Ly 4 --Nup 7 --Ndn 7 --n_rand 200 --m 120 --n_jobs 0` with beta values from 0.1 to 8.

Use `--help` for all options. Both `--Nup` and `--Ndn` must be specified to fix the two particle numbers. In `gs.py`, specifying just one silently produces a grand-canonical calculation; avoid doing so. Ground-state `--kx`/`--ky` select a momentum sector; these do not guarantee the global ground state. `--scan_kblocks` searches the sectors serially despite its help text saying parallel, and small or empty symmetry sectors may need separate checks.

Both commands append `.csv` if needed. Ground-state output has one row with total `E0`, `E0_per_site`, density and doublon density, model parameters, symmetry sector and basis size. Thermal output has one row per beta: total `E`, `E_err`, energy per site, density and doublon values and bootstrap errors, plus site-resolved occupations and selected model parameters. The output currently does not record either seed, particle counts, bootstrap count, or full CLI. Save the command and environment separately with the output.

`--seed` (default 1234) controls the random Lanczos vectors. `--bootstrap-seed` makes bootstrap resampling repeatable using a separate generator shared across observables; the default `None` uses an entropy-seeded generator. Both seeds must be recorded for a reproducible run. Fixing them controls randomness in this implementation; library versions and numerical hardware can still affect results. Validate the estimator and compare to an independent reference before treating its output as a benchmark.

For a spinless t–V reference, `spinless_reference.py` provides two methods.
The default `--method dense` computes the exact spectrum and a TPQ estimate,
and is intended for small Hilbert spaces. `--method sparse` avoids dense
diagonalization: it propagates batches of random vectors in imaginary time,
normalizes them between β values, and accumulates the squared unnormalized
norm for each vector as its weight. It estimates uncertainty by bootstrapping
whole random-vector trajectories. The output also records the weight effective
sample size; this does not measure autocorrelation or propagator error.

For example, a small 2×2 CPU check with 1,024 vectors is:

```bash
python tpq/spinless_reference.py --method sparse --Lx 2 --Ly 2 \
  --n-fermions 2 --V 1 --n-vectors 1024 --betas 0,0.5,1,2 \
  --seed 1234 --bootstrap-seed 5678 --out-prefix /tmp/spinless_tpq
```

For the 4×4, seven-particle, V=6.5 model, use `--Lx 4 --Ly 4
--n-fermions 7 --V 6.5`; choose β values and a fresh output prefix. This is a
larger calculation. `--batch-size` controls how many vectors are propagated
at once. Sparse output has no exact-energy value; its TPQ uncertainties are
bootstrap standard errors. Random-vector and bootstrap seeds are recorded in
the output metadata.
