# DQMC density-tuning reference

This directory contains the DQMC density-tuning code and instructions. It is adapted from the SmoQyDQMC.jl 1.0.26 `hubbard_square_density_tuning.jl` tutorial; the applicable upstream MIT license and copyright notice are in `LICENSE-SmoQyDQMC.txt`. See the [SmoQyDQMC repository](https://github.com/SmoQySuite/SmoQyDQMC.jl) and its [reference article](https://scipost.org/10.21468/SciPostPhysCodeb.29).

This is a **grand-canonical density-tuning** calculation. It does not fix N↑ and N↓ exactly. The small examples below test execution and one noninteracting energy; they are not converged dQMC results or the paper's data.

## Tested local environment and isolated installation

The packaged `Project.toml` and `Manifest.toml` were tested on macOS Apple Silicon with Julia **1.11.7**, SmoQyDQMC **1.0.26** and MPI.jl **0.20.22**. A one-process smoke test completed in a fresh Julia depot. Linux/GPU, external MPI installations and multi-process execution have not been tested with this environment.

Download and install Julia from its [official downloads](https://julialang.org/downloads/) for your platform. For reproducibility of the tested Mac case, the 1.11.7 macOS Apple Silicon archive used was:

```bash
curl -fL -o /tmp/julia-1.11.7-macaarch64.tar.gz \
  https://julialang-s3.julialang.org/bin/mac/aarch64/1.11/julia-1.11.7-macaarch64.tar.gz
curl -fL -o /tmp/julia-1.11.7.sha256 \
  https://julialang-s3.julialang.org/bin/checksums/julia-1.11.7.sha256
shasum -a 256 /tmp/julia-1.11.7-macaarch64.tar.gz
grep 'julia-1.11.7-macaarch64.tar.gz' /tmp/julia-1.11.7.sha256
```

Compare the two hashes before extracting. Both gave `74df9d4755a7740d141b04524a631e2485da9d65065d934e024232f7ba0790b6` during the test. Then:

```bash
mkdir -p /tmp/finiteT-julia
# Run only after checking the checksum:
tar -xzf /tmp/julia-1.11.7-macaarch64.tar.gz -C /tmp/finiteT-julia
export JULIA_BIN=/tmp/finiteT-julia/julia-1.11.7/bin/julia
# A fresh depot avoids modifying an existing ~/.julia installation.
export JULIA_DEPOT_PATH=/tmp/finiteT-dqmc-depot
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$JULIA_BIN" --startup-file=no --project=dqmc -e 'using Pkg; Pkg.instantiate()'
```

Run these commands from the release root; `Pkg.instantiate()` needs network access on a fresh depot. `/tmp` is illustrative and may be cleared by the system. On Linux or another architecture use the corresponding official Julia build and checksum, and test its compatibility independently. To use an already installed Julia 1.11.7, set `JULIA_BIN` to that executable instead of downloading.

## Tiny fixed-seed runs

Both commands below run one MPI process on the CPU. MPI still requires a local listener socket even with one process; restricted execution environments may have to allow that socket. Pick **new, empty** output directories. The script refuses to overwrite a nonempty directory.

```bash
"$JULIA_BIN" --startup-file=no --project=dqmc \
  dqmc/smoke_single_cpu.jl /tmp/dqmc-interacting

"$JULIA_BIN" --startup-file=no --project=dqmc \
  dqmc/smoke_single_cpu.jl /tmp/dqmc-free free
python3 dqmc/check_free_fermion.py /tmp/dqmc-free
```

Each uses L=4, β=0.2, Δτ=0.1, target density 1, initial μ=0, t′=0, 10 thermalization updates, 50 measurement updates, five bins, one process and seed 12345. The first uses U=2 and the `free` mode uses U=0. The wrapper writes `run_config.toml` with parameters, versions, seed and `status`; on completion the output contains one `complete_hubbard_square_...` directory with `model_summary.toml`, `simulation_info_pID0_sID1.toml`, `global_stats.csv`, `local_stats.csv`, correlation data and compressed bins.

On the tested Mac, two U=2 runs in separate directories with the fixed seed had byte-identical processed global/local statistics, including a repeat from a freshly installed depot. This is a short reproducibility check, not a convergence claim. For the U=0 test the independent `check_free_fermion.py` compares the total hopping energy to the exact L=4 grand-canonical free-fermion trace at μ=0: measured −6.197596800 vs exact −6.197596822, difference 2.16e−8 (the CSV itself has eight decimal places).

## Density-tuning command-line interface

The density-tuning entry point has twelve positional arguments:

```text
sID U tprime target_density mu_initial L beta N_therm N_updates N_bins checkpoint_freq_hours delta_tau
```

It defaults to `seed=abs(rand(Int))` internally, records its chosen seed in per-process simulation metadata, and does **not** expose a seed in that CLI. The `smoke_single_cpu.jl` wrapper passes a fixed seed explicitly and rejects multi-process use rather than silently assigning streams. Independent per-rank RNG streams are required for seeded multi-process runs.

For new calculations, assess uncertainty, sign-problem control and finite-Δτ effects.

## Exporting an energy point

For a completed **single-orbital, homogeneous** run with zero onsite-energy term, `export_energy.py` derives the total energy of the conventional Hamiltonian `K + U n_up n_down` from the processed statistics:

```bash
python3 dqmc/export_energy.py /path/to/complete_hubbard_square_... /tmp/dqmc-energy.csv
```

It requires both periodic lattice dimensions to exceed two: short periodic lattices can count duplicate hopping measurements differently from the propagated matrix. It reads every recorded hopping ID separately, uses the observed density for the conversion from SmoQyDQMC 1.0.26's `shifted=false` interaction `U(n_up-1/2)(n_down-1/2)` to `U n_up n_down`, and excludes the grand-canonical `-μN` term. For `shifted=true`, no correction is applied. The output includes β, Δτ, size, U, density, chemical potential and the individual components, and refuses to overwrite a file. It is a **grand-canonical point estimate**, not a fixed-particle-number energy; matching mean density does not make the two ensembles identical. It does not compute an uncertainty: the component estimators are correlated and their reported standard deviations cannot be combined without the binned joint data.

For supported single-process, homogeneous periodic L>2 runs with complete aligned bins, `export_energy_bins.jl` additionally computes a joint sign-weighted jackknife uncertainty for the total conventional energy. It keeps hopping, interaction and density correlations together; run `julia --project=dqmc dqmc/export_energy_bins.jl /path/to/complete_hubbard_square_... /tmp/dqmc-energy-bins.csv`. This bin estimate does not correct autocorrelation, thermalization or Trotter error.
