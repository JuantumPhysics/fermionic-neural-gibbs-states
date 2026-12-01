# Replotting the paper figures

The notebooks and grouped scripts below draw the manuscript's individual
panels from the clean data already in `data/`. They do **not** run a simulation
and do not require the old research directory, JAX or NetKet for plotting.
Each panel's README under `data/fig.../` describes the source, preparation,
scientific interpretation and limitations. The figure inventory in
`data/FIGURE_INVENTORY.md` maps all manuscript panels.

| Notebook | Command-line entry point | Panels |
| --- | --- | --- |
| `benchmark_L4_figures.ipynb` | `analysis/benchmark_L4_figures.py` | Fig. 1, Fig. 13 and Fig. 14; optional spatial-average Fig. 14 alternative |
| `hubbard_L8_figures.ipynb` | `analysis/hubbard_L8_figures.py` | Fig. 2 and Figs. 10, 15, 16 |
| `optimization_figures.ipynb` | `analysis/optimization_figures.py` | Figs. 3–9 and 11–12 |

For example, from the release root:

```sh
python analysis/benchmark_L4_figures.py --list
python analysis/benchmark_L4_figures.py 1a 1b 1c --output-dir /tmp/paper-l4
python analysis/hubbard_L8_figures.py 2d 2e --output-dir /tmp/paper-spin
python analysis/optimization_figures.py 3 4 --format png --output-dir /tmp/paper-optimization
# This alternative is not included in the default L4 group:
python analysis/benchmark_L4_figures.py 14spatial --output-dir /tmp/paper-doublon-average
```

Omit panel names to generate the whole group, except for the explicitly optional
Fig. 14 alternative. Output formats are PDF (default), PNG and SVG. Each command
checks that none of its output files exist before plotting and preserves the
inputs. Choose new output directories for subsequent runs. Use these grouped entry points or the per-panel `analysis/plot_fig*.py` scripts for the packaged data.

## Jupyter

Start Jupyter from the release root or `notebooks/`, open a notebook and run
the cells. The setup cell creates a new temporary output directory and prints
its path; set `output_dir` to a directory of your choice if you want to retain
plots. Each panel cell calls the same code as the command line and displays a
PNG. Rerun the setup cell for a fresh output directory before rerunning a panel;
existing files are not overwritten.

You need a Python environment with NumPy, SciPy and Matplotlib for the plots,
and JupyterLab plus an IPython kernel for the notebooks. For example, create a
separate environment (so the simulation lock is not silently changed), install
`numpy scipy matplotlib jupyterlab ipykernel`, then run `jupyter lab` from the
release directory. The pinned macOS simulation environments are described in
the main README; a separate pinned notebook environment has not yet been
validated. The notebooks are ordinary `.ipynb` files and do not need Jupytext.
Figure 2D/E use four times the Fourier transform of the connected spin correlation by default. Fig. 13 left uses combined NQS and TPQ uncertainty. Fig. 14 shows NQS one-site values; the spatial-average plot is also available.
