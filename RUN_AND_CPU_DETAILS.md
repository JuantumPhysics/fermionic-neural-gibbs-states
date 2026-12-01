# Running the code and handling output

Run the commands below from the release directory. Installation
and tested software versions are in [README.md](README.md) and
[GPU_INSTALL.md](GPU_INSTALL.md). Figure configurations and data are documented in [FIGURE_DATA_SOURCES.md](FIGURE_DATA_SOURCES.md).

## Small thermal example

```bash
./examples/l4_hubbard.sh seed=123 exp_name=example_l4_u4
./examples/l4_hubbard.sh seed=123 exp_name=example_l4_no_edges model.use_edge_int=False
```

Arguments after the script name are OmegaConf `key=value` overrides. The
example uses a 4×4 Hubbard model with seven particles per spin, two layers,
width 24, four heads, backflow, Jastrow and one determinant. It starts at
β=0.2, targets U=4, and enables importance sampling. Its default continuation
ends at β=0.4; set `thermal.beta_final` to extend it. This is a small
example. A run with these settings and seed 123 on one H100 took approximately
3 hours 49 minutes, yielding −3.717 ± 0.157 at β=0.4. A shorter L=4 GPU
wiring test is also available. [GPU_INSTALL.md](GPU_INSTALL.md) gives that shorter command and
its expected output. Neither run establishes convergence for other settings.

Use a fresh `exp_name` for every run: existing output can be reused or
intermediate files overwritten. The output directory is
`<folder>/runs/thermal/<exp_name>/`. It contains the configuration,
checkpoints, `tevo.log` for the work stage, and `tevo_part2.log` for cooling.
A completed run writes `finished.yaml`. Preserve the full run directory if you
intend to restart it. The work and cooling stages write their latest
checkpoints to separate directories. Figure recipes also save numbered restart
points every 10 evolution steps by default (`thermal.save_uchpt_every`); the
fidelity optimizer retains backtracking and loss re-estimation.

## Seeds and sharding

Pass a top-level integer such as `seed=123`; it is recorded in `config.yaml`
and used to derive separate random streams. Omitting it uses entropy-based
initialization. A fixed seed does not guarantee identical
trajectories across all devices, software versions or sampling settings.

For a direct unsharded CPU invocation, set
`NETKET_SHARDING=0 FINITET_DISABLE_SHARDING=1`. For a two-logical-CPU smoke
check with NetKet 3.23, run `./examples/smoke_l2_sharded.sh seed=123
exp_name=smoke_l2_sharded`. The number of logical CPUs can be changed with
`FINITET_CPU_DEVICES`. The tested two-GPU setup and explicit device selection
are described in [GPU_INSTALL.md](GPU_INSTALL.md).

## Read and plot energy

Runs write native JSON logs. Use `read_energy_log` or `read_energy_run` from
Python to obtain plotting-ready records directly; see
[analysis/THERMAL_OUTPUT.md](analysis/THERMAL_OUTPUT.md) for a complete
notebook or script example. CSV export is optional.

```bash
python analysis/export_energy.py runs/thermal/example_l4_u4/tevo_part2.log energy.csv
python analysis/plot_energy.py energy.csv energy.png
```

The CSV columns are `beta,energy,sigma`; β is twice the logged cooling time.
Work-stage time is a different coordinate and must not be interpreted as a
cooling β. The exporter preserves repeated restart-boundary entries by default;
`--deduplicate-identical` removes only identical consecutive entries and
rejects conflicts. Export and plotting do not overwrite existing outputs unless
`--overwrite` is supplied. To add a new run to a paper-format NQS table, choose the matching figure and
a new destination. For example:

```bash
mkdir -p /tmp/fig1c-new
cp data/fig1c/{tpq.csv,ground_state.csv,metadata.json} /tmp/fig1c-new/
python analysis/export_figure_data.py runs/thermal/example_l4_u4 /tmp/fig1c-new/nqs.csv --figure 1c --base-table data/fig1c/nqs.csv
python analysis/plot_fig1c.py /tmp/fig1c-new/fig1c.pdf --data-dir /tmp/fig1c-new
```

The exporter reads both native work and cooling logs, validates the physical
sector, and writes the same column schema as the selected figure data. It also
supports `--figure 1a`, `--figure 1b` and `--figure 2a`; omit `--base-table` for a table
containing just the new run. The Fig. 1B schema holds one trajectory and does not support `--base-table`. Use a new run name and output path. This exporter
covers energy tables, not every observable in every figure. For Fig. 13 diagnostics from a new run, see [analysis/FIG13_ENERGY.md](analysis/FIG13_ENERGY.md).

`thermal.n_samples_dump=0` disables sample snapshots. A positive value must be
a multiple of the state sample count. If snapshots are enabled in both stages,
the same β filename may occur at the stage boundary; the code warns before
writing over it. See [analysis/FIG2_SAMPLES.md](analysis/FIG2_SAMPLES.md) for
sample analysis and normalization choices.

## Ground state, full sum and blurring

```bash
./examples/groundstate_l4.sh seed=123 exp_name=groundstate_l4
./examples/fullsum_l2.sh spinful exp_name=fullsum_spinful
./examples/fullsum_l2.sh spinless exp_name=fullsum_spinless
```

The full-sum examples enumerate a small doubled Hilbert space and use ordinary
SR, not minSR. They are short wiring checks, not converged thermal results.
NetKet's 2×2 graph has a different boundary convention from a larger periodic
grid. The ground-state example and its output are described in
[analysis/GROUNDSTATE_OUTPUT.md](analysis/GROUNDSTATE_OUTPUT.md).

Sample blurring is available with, for example, `thermal.blur=0.5`; it is off
by default. It cannot be combined with full summation or the separate
importance sampler. Its behavior near exact wavefunction nodes needs care.

## Figure and reference workflows

`examples/figure1a.sh`, `figure1b.sh`, `figure1c.sh` and `figure2a.sh` print commands based on
saved configurations; add `--execute` to run one. The L=4 Fig. 1A and 1C recipes include their corresponding optimization
schedules. Use
`python examples/figure_thermal.py --help` for the available cases and required
run settings. Every recipe uses the final single-determinant backflow and
Jastrow model; `--edge` controls edge interactions. Fig. 13 uses the Fig. 1C trajectories and reference data.
The grouped scripts and notebooks replot the clean selected inputs in `data/`;
see [notebooks/README.md](notebooks/README.md) and each panel's README.

See [FIGURE_DATA_SOURCES.md](FIGURE_DATA_SOURCES.md) for the figure data. Separate TPQ and dQMC installation and usage instructions are in [tpq/README.md](tpq/README.md) and [dqmc/README.md](dqmc/README.md).
