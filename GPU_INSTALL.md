# Install and run on Linux with an NVIDIA GPU

The tested GPU environment is Linux x86-64, Python 3.11.18, JAX and
JAXLIB 0.10.2, NetKet 3.23.0 and Flax 0.12.8, on an NVIDIA H100 NVL with
GPU driver 595.91.07. The Python dependency snapshot is
`requirements-linux-gpu.txt`. The CUDA libraries in that snapshot
are Python wheels; a separate system CUDA toolkit is not required. The NVIDIA
driver must already be installed and available to the process. The setup was
not tested on other operating systems or GPUs.

[JAX's installation guide](https://docs.jax.dev/en/latest/installation.html)
says its CUDA 12 wheels require an NVIDIA GPU with compute capability 5.2 or
newer and a Linux driver version at least 525. A sufficiently recent driver may
be needed for features in the installed CUDA packages; check the JAX guide
and your site's instructions. `nvidia-smi` shows the GPU and driver. The CUDA
version displayed there is driver compatibility information, not necessarily
the version installed in the Python environment.

## Create an environment

Run the following from the release directory. Obtain Python
3.11.18 first using your site or operating system's Python installation method.
Choose a new virtual environment path with adequate disk space; the NVIDIA
wheels require several gigabytes. Do not install these Linux CUDA requirements
into the separate macOS or QuSpin environments.

```bash
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-linux-gpu.txt
python -m pip check
```

The version-pinned file is the complete resolved snapshot from the tested
server. A fresh Linux x86-64 environment using the snapshot passed dependency
checking and imported the listed versions; the original environment was also
run on the GPU. Wheels, driver compatibility and system configuration may vary
on another machine. `requirements-linux-gpu.in` lists the direct dependencies
used to resolve the snapshot; installing that file can resolve different
transitive versions. Neither file is a universal cross-platform lockfile.

## Select and check the GPU

Use a GPU assigned to you by your scheduler or system administrator. A
visibility mask is not a reservation. For a workstation, the example below
selects physical GPU 0; change it to your assigned index or UUID. On a managed
cluster, respect its existing `CUDA_VISIBLE_DEVICES` assignment instead of
blindly replacing it.

```bash
nvidia-smi
export CUDA_VISIBLE_DEVICES=0  # Replace with your allocated GPU or UUID.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda
export NETKET_SHARDING=0 FINITET_DISABLE_SHARDING=1
env -u LD_LIBRARY_PATH python - <<'PY'
import sys
import flax, jax, jaxlib, netket
print('Python:', sys.version.split()[0])
print('JAX:', jax.__version__, 'JAXLIB:', jaxlib.__version__)
print('NetKet:', netket.__version__, 'Flax:', flax.__version__)
devices = jax.devices()
print('Devices:', devices)
assert len(devices) == 1 and devices[0].platform in ('gpu', 'cuda'), 'Expected one GPU'
print('GPU calculation:', float(jax.numpy.dot(jax.numpy.array([1., 2., 3.]),
                                               jax.numpy.array([1., 2., 3.]))))
PY
```

The calculation should print `14.0`, and the listed device should be a GPU.
The check and example remove `LD_LIBRARY_PATH` for those processes because
the installed wheels provide CUDA libraries; JAX notes that this variable can
override them. If your site requires specific library paths, consult its
configuration before changing this command. Do not proceed on an unexpected
CPU fallback. The check below uses one GPU; the multi-GPU instructions are in
the next section.

## Run a short example and inspect output

With the environment and variables above still active, choose a fresh output
directory. This is the same small 1,024-sample wiring test used for the GPU
check; it is **not** a converged physical calculation.

```bash
env -u LD_LIBRARY_PATH ./examples/smoke_l2.sh folder=./example-output exp_name=smoke_l2_gpu seed=123 \
  model.n_layers=1 model.n_hidden_dim=4 model.n_heads=2 model.n_per_orb=4
python analysis/export_energy.py \
  example-output/runs/thermal/smoke_l2_gpu/tevo_part2.log example-output/energy.csv
MPLBACKEND=Agg python analysis/plot_energy.py example-output/energy.csv example-output/energy.png
```

Successful completion produces `finished.yaml`, `tevo.log`, `tevo_part2.log`
and checkpoints under `example-output/runs/thermal/smoke_l2_gpu/`, plus the
CSV and PNG above. Export and plot commands refuse to overwrite existing
outputs. On the tested H100 the three cooling points at β = 0.02, 0.03 and
0.04 had energies -0.727087 ± 0.062038, -0.715340 ± 0.061069 and
-0.647992 ± 0.051609. Different platforms or software may not reproduce the
same random trajectory; the example is short and not a reference energy.
A short 4×4 Hubbard GPU run with 1,024 samples and the model from
`examples/l4_hubbard.sh` also completed both stages and exported its energy.
It used importance sampling, only two iterations and β=0.02–0.04, so it does not validate the
default longer example or demonstrate convergence.

To repeat that short L=4 wiring check from the release directory:

```bash
env -u LD_LIBRARY_PATH ./examples/l4_hubbard.sh \
  folder=./example-output-l4 exp_name=l4_hubbard_gpu_smoke seed=123 \
  model.n_chains=32 model.chunk_size=32 model.chunk_size_bwd=32 \
  vmc.n_iters=2 beta0=0.02 thermal.beta=0.02 thermal.beta_final=0.04 \
  thermal.n_iters=2 thermal.n_iters_first=2 thermal.sep_init_n_iters=2 \
  thermal.verbose=1
python analysis/export_energy.py \
  example-output-l4/runs/thermal/l4_hubbard_gpu_smoke/tevo_part2.log \
  example-output-l4/energy.csv
MPLBACKEND=Agg python analysis/plot_energy.py \
  example-output-l4/energy.csv example-output-l4/energy.png
```

It writes the same output types as the L=2 example. On the tested H100, the
cooling energy estimates at β=0.02, 0.03 and 0.04 were 9.745 ± 0.398,
10.137 ± 0.125 and 10.019 ± 0.141, respectively. They are **unconverged smoke
outputs**, provided to check the run and data pipeline, not paper results or
accuracy targets; stochastic results may differ across environments.

A separate spinless L=2 full-sum run using ordinary SR also completed on the
tested GPU and agreed with a CPU run to numerical precision. For the proposed
4×4 example and plotting the paper data, see [README.md](README.md).

## Two GPUs on one machine

The following short test uses one JAX process per GPU, with an explicit list
of two **allocated** devices. It does not reserve GPUs. Replace `0,1` with
the indices or UUIDs assigned to you; if your scheduler has set
`CUDA_VISIBLE_DEVICES`, use the same identifiers from that assignment. Choose
a fresh output directory. The launcher sets NetKet sharding and starts both
processes; do not also run it with `mpirun` or multiple scheduler tasks.

```bash
export CUDA_VISIBLE_DEVICES=0,1  # Replace with the devices assigned to you.
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
# Required on the tested server; other systems may allow their default transport.
export NCCL_P2P_DISABLE=1
export FINITET_DISABLE_LOCAL_DIAGNOSTICS=1 MPLBACKEND=Agg
env -u LD_LIBRARY_PATH python examples/run_multi_gpu.py --devices "$CUDA_VISIBLE_DEVICES" -- \
  Lx=2 Ly=2 n_per_spin=1 seed=123 folder=./example-output-multigpu exp_name=smoke_l2_gpu \
  model.n_samples=1024 model.n_chains=32 model.chunk_size=32 model.chunk_size_bwd=32 \
  model.n_layers=1 model.n_hidden_dim=4 model.n_heads=2 model.n_per_orb=4 \
  model.name=lastv3 model.small_det=True model.n_det=1 model.use_bf=True model.use_j=True \
  model.new_jast=True model.use_edge_int=True model.use_site_exch=True \
  vmc.use_thf=True vmc.V0=0 vmc.n_iters=2 thermal.Vt=1 thermal.beta=0.02 beta0=0.02 \
  thermal.beta_final=0.04 thermal.dt=0.01 thermal.n_iters=2 thermal.n_iters_first=2 \
  thermal.sep_init=True thermal.sep_init_n_iters=2 thermal.minsr_method=5 \
  thermal.reuse_dthetadt=False thermal.dt_Ic=null thermal.n_samples_dump=0
```

On the tested pair of H100 NVLs, this configuration completed both stages;
the work and cooling energies agreed with the corresponding one-GPU run within
1.11e-16 and final parameters within 7.53e-16. A separate two-process checkpoint
test reproduced cached and subsequent samples. This is a short wiring and
arithmetic check, not a converged calculation or a validation on other GPU
systems. The tested configuration uses one process per GPU and the transport
setting above. If your assigned GPUs or interconnect differ,
test the configuration on your system. The launcher is for a single machine;
multi-node launch is a separate setup.

## Scratch-only setup on a shared server

When home storage is restricted, put the environment, package caches,
compilation caches, temporary files and output under your allocated scratch
space. The following example uses `uv` 0.13.6 and a **new** directory;
replace the path with an appropriate scratch path for your account, and run
from the release root.

```bash
export FINITET_RUNTIME=/scratch/YOUR_USER/finiteT-runtime
mkdir -p "$FINITET_RUNTIME"/{cache/{pip,python,matplotlib,numba,jax,cuda},data,config,tmp,python,bin}
export UV_CACHE_DIR="$FINITET_RUNTIME/cache"
export UV_PYTHON_CACHE_DIR="$FINITET_RUNTIME/cache/python"
export UV_PYTHON_INSTALL_DIR="$FINITET_RUNTIME/python"
export UV_PYTHON_BIN_DIR="$FINITET_RUNTIME/bin"
export UV_PYTHON_INSTALL_BIN=0
export PIP_CACHE_DIR="$FINITET_RUNTIME/cache/pip"
export XDG_CACHE_HOME="$FINITET_RUNTIME/cache"
export XDG_DATA_HOME="$FINITET_RUNTIME/data"
export XDG_CONFIG_HOME="$FINITET_RUNTIME/config"
export TMPDIR="$FINITET_RUNTIME/tmp"
export MPLCONFIGDIR="$FINITET_RUNTIME/cache/matplotlib"
export NUMBA_CACHE_DIR="$FINITET_RUNTIME/cache/numba"
export JAX_COMPILATION_CACHE_DIR="$FINITET_RUNTIME/cache/jax"
export CUDA_CACHE_PATH="$FINITET_RUNTIME/cache/cuda"
export CUDA_VISIBLE_DEVICES=  # Installation and dependency checks use no GPU.
uv --no-config python install 3.11.18
uv --no-config venv --python 3.11.18 "$FINITET_RUNTIME/venv"
uv --no-config pip install --python "$FINITET_RUNTIME/venv/bin/python" -r requirements-linux-gpu.txt
uv --no-config pip check --python "$FINITET_RUNTIME/venv/bin/python"
source "$FINITET_RUNTIME/venv/bin/activate"
```

Keep these variables set in each session, and supply a scratch `folder=` to
run scripts. Then select an allocated GPU and perform the checks above. `uv`
is a separate prerequisite for this scratch-specific method; see the
[uv documentation](https://docs.astral.sh/uv/) and its
[storage guide](https://docs.astral.sh/uv/reference/storage/). Other setup
methods can use the regular Python `venv` instructions above with equivalent
cache and temporary-directory settings.
