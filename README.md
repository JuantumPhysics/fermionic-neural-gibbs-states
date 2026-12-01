# Finite-temperature neural quantum states for fermions

This package contains the simulation code, numerical figure data and plotting workflows for the paper. See [figure data sources](FIGURE_DATA_SOURCES.md) for the data and associated configurations.

## Citation

If you use this code or data in your research, please cite [Fermionic neural
Gibbs states](https://arxiv.org/abs/2512.04663) by Jannes Nys and Juan Carrasquilla:

```bibtex
@article{NysCarrasquilla2025,
  title         = {Fermionic neural Gibbs states},
  author        = {Nys, Jannes and Carrasquilla, Juan},
  year          = {2025},
  journal       = {arXiv preprint arXiv:2512.04663},
  doi           = {10.48550/arXiv.2512.04663},
  url           = {https://arxiv.org/abs/2512.04663}
}
```

The same citation is available in [CITATION.cff](CITATION.cff).

## Licence

The project code and documentation are available under the [MIT licence](LICENSE).
The authors dedicate their rights in the numerical data to the public domain
under [CC0 1.0](data/LICENSE-CC0-1.0.txt). Third-party material retains its
original terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the
data-source notes in [data/README.md](data/README.md).

## Plot the figures

The clean input tables are in `data/`; each panel's README explains its sources and transformations. The [figure index](data/FIGURE_INVENTORY.md) maps panels to their data. Use the grouped scripts to list available panels or render selected ones:

```bash
python analysis/benchmark_L4_figures.py --list
python analysis/benchmark_L4_figures.py 1a 1b 1c --output-dir /tmp/paper-l4
python analysis/hubbard_L8_figures.py 2d 2e --output-dir /tmp/paper-spin
python analysis/optimization_figures.py 3 4 --format png --output-dir /tmp/paper-optimization
```

The matching notebooks in `notebooks/` can be opened in Jupyter and run panel by panel. Plotting needs NumPy, SciPy and Matplotlib; JupyterLab and an IPython kernel are optional notebook dependencies. See [notebooks/README.md](notebooks/README.md) for installation, options, and validation limits. These workflows draw standalone panels, not pixel-identical composite pages. Output files are never overwritten implicitly.

Fig. 2D/E use four times the Fourier transform of the connected spin correlation. Fig. 13 uses the combined NQS and TPQ uncertainty. Fig. 14 shows the single-site doublon estimator; a spatial-average plot is also available as panel `14spatial`.

## Install and run on macOS CPU

Run the commands below from the release directory after installing Python 3.11.18. The tested CPU stack is NetKet 3.23.0, JAX/JAXLIB 0.10.2 and Flax 0.12.8 on Apple Silicon. The requirements file is a snapshot of that macOS environment, not a Linux/CUDA lockfile:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-macos-cpu-netket323.txt
python -m pip check
export NETKET_SHARDING=0 FINITET_DISABLE_SHARDING=1
./examples/smoke_l2.sh seed=123 exp_name=smoke_l2
python analysis/export_energy.py runs/thermal/smoke_l2/tevo_part2.log energy.csv
python analysis/plot_energy.py energy.csv energy.png
```

For the older tested CPU stack, `requirements-macos-cpu.txt` records NetKet 3.19.2 and JAX/JAXLIB 0.5.3. See [RUN_AND_CPU_DETAILS.md](RUN_AND_CPU_DETAILS.md) for additional examples, software details and limitations. A separate QuSpin environment is described in [tpq/README.md](tpq/README.md); Julia dQMC setup is in [dqmc/README.md](dqmc/README.md).

For NVIDIA Linux, see [GPU_INSTALL.md](GPU_INSTALL.md) for installation, GPU verification, single- and two-GPU examples, and scratch-only instructions for shared servers. The guide records the tested H100 environment, measured smoke output and its limits.

## Run the paper-scale simulations

Both main scripts use the final `lastv3` model. It is selected by default and
is the only supported model choice. All thermal-run recipes use one determinant,
backflow and Jastrow. Use `--edge on` or `--edge off` to select edge
interactions. The entry points are:

- `examples/figure1a.sh`: L=4 spinless, with cases `1a-beta025` and `1a-beta05`.
- `examples/figure1b.sh`: L=4 spinless, case `1b-v65` (N=7, V=6.5).
- `examples/figure1c.sh`: L=4 Hubbard, with cases `1c-u1`, `1c-u2`, and `1c-u4`. These trajectories also supply Fig. 13.
- `examples/figure2a.sh`: L=8 Hubbard, with cases `2a-u2-n26`, `2a-u2-n28`, `2a-u4-n26`, and `2a-u6p5-n26`. The U=4, N↑=N↓=26 case also saves samples used for the spin observables in Fig. 2.

The model implementation is in `src/models/finiteT/last_fast_v3.py`, with
shared components in `shared.py` and the current Jastrow in `jastrow.py`.
`main.py` and `jastrow_legacy.py` support the basic initial state; `thermal.py`
provides its thermal-orbital initialization.

For example, inspect the L=8 U=4 command without launching it:

```bash
./examples/figure2a.sh 2a-u4-n26 --seed 123 --edge on \
  --exp-name fig2_u4 --folder ./figure-output
```

Add `--execute` to launch. L=8 calculations are computationally expensive.

To inspect the available figure-run recipes and their required options, run
`python examples/figure_thermal.py --help`. For example, the following prints
the command derived from a saved Fig. 1C configuration without running it:

```bash
./examples/figure1c.sh 1c-u4 --seed 123 --edge on \
  --exp-name fig1c_u4 --folder ./figure-output
```

Add `--execute` to run a printed recipe. `figure1a.sh` and `figure2a.sh`
select their respective cases (Fig. 1A recipes cover β₀=0.25 and 0.5); Fig. 13 uses the Fig. 1C trajectories and
reference data. Use `--seed` to set and record the random seed for each run. See [FIGURE_DATA_SOURCES.md](FIGURE_DATA_SOURCES.md)
for the saved configurations and source details.

For a direct **unsharded** CPU invocation of `finiteT-main.py`, set both `FINITET_DISABLE_SHARDING=1` and `NETKET_SHARDING=0`. The first flag configures the entry point, and the second configures NetKet. For deliberate multi-device CPU or GPU runs, use the relevant documented sharding setup instead.

The sampled smoke examples use at least 1,024 samples by default and are short wiring checks. On NetKet 3.23, `./examples/smoke_l2_sharded.sh seed=123 exp_name=smoke_l2_sharded` uses two logical CPUs. Fixed-input and short seeded one-/two-CPU tests agreed to floating-point precision, but these are not GPU or long-run convergence tests. NetKet's 2×2 lattice has a short-lattice boundary convention.

The single-determinant 4×4 Hubbard example, with N↑=N↓=7, two layers, width 24, four heads, backflow and Jastrow, is:

```bash
./examples/l4_hubbard.sh seed=123 exp_name=example_l4_u4
# Optional edge-interaction switch, with a different output name:
./examples/l4_hubbard.sh seed=123 exp_name=example_l4_no_edges model.use_edge_int=False
```

This small example uses 1,024 samples, U=4, importance sampling and a final β of 0.4. A run of these settings with seed 123 on one H100 took approximately 3 hours 49 minutes and gave an energy of −3.717 ± 0.157 at β=0.4. Sampled results and runtime vary across environments. Settings, ground-state runs, optional blurring and the output layout are explained in [RUN_AND_CPU_DETAILS.md](RUN_AND_CPU_DETAILS.md). Choose a fresh experiment name: run outputs can otherwise be reused or overwritten. A top-level seed controls and records the random streams for the run.

During a run, `python analysis/monitor_thermal_run.py PATH_TO_EXPERIMENT` summarizes saved work and cooling energies and each projection's recorded infidelity, backtracks and, when present, weight effective sample sizes. Set `thermal.log_weight_diagnostics=True` to record the latter; its default is false. These ESS values describe weight concentration only, not autocorrelation. Logs can lag while the program is running; logged losses and energy error bars do not establish convergence. Work-stage time is not equilibrium inverse temperature. Check retained checkpoints independently against the appropriate stage reference.

### Ground state

For a ground-state calculation, `./examples/groundstate_l4.sh seed=123 exp_name=groundstate_l4` supplies a 4×4 recipe. Use a fresh name and adjust settings as described in
[RUN_AND_CPU_DETAILS.md](RUN_AND_CPU_DETAILS.md).

## Small exact calculations and checks

```bash
./examples/fullsum_l2.sh spinful exp_name=fullsum_spinful
./examples/fullsum_l2.sh spinless exp_name=fullsum_spinless
NETKET_SHARDING=0 PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py'
JAX_PLATFORMS=cpu NETKET_SHARDING=1 XLA_FLAGS=--xla_force_host_platform_device_count=2 PYTHONPATH=. python tests/check_minsr_conventions.py
```

Full summation uses ordinary SR, not minSR. Short runs are wiring checks and do not establish convergence. `thermal.blur` is off by default and available for sampled evolution; it cannot be combined with full summation or the separate importance sampler. The bridge kernel can produce nonfinite fidelity at exact wavefunction nodes.

## Code and output

- `finiteT-main.py`, `groundstate-main.py`, `src/` and `fidelity/src/` contain the simulation code. `examples/` contains small, ground-state and figure-based run recipes; `configs/figure_runs/` records selected figure configurations.
- Native JSON logs can be read directly in Python using `analysis.plotting.read_energy_log` and `read_energy_run`; see [THERMAL_OUTPUT.md](analysis/THERMAL_OUTPUT.md). `analysis/export_energy.py` also exports cooling energies from a new run to CSV. `analysis/export_figure_data.py` exports new runs in the paper's Fig. 1A, 1B, 1C/13 and 2A NQS table schemas; see [RUN_AND_CPU_DETAILS.md](RUN_AND_CPU_DETAILS.md). The ground-state exporter is documented in [GROUNDSTATE_OUTPUT.md](analysis/GROUNDSTATE_OUTPUT.md).
- Logs can contain repeated restart-boundary times; raw logs are preserved, and deduplication is explicit. Periodic snapshot dumps can overwrite a shared stage-boundary filename, with a warning. See [RUN_AND_CPU_DETAILS.md](RUN_AND_CPU_DETAILS.md) for the sample-count and stage rules.
- `data/` contains clean, selected plot inputs with source hashes. Keep the entire folder together: some panels reuse data from other panels.
