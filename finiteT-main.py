# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.16.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# +
# ### ONLY FOR TESTING PURPOSES!!!
# import os
# # Force XLA to expose 8 fake CPU devices
# os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=8'
# # Hide any GPUs
# os.environ['CUDA_VISIBLE_DEVICES'] = ''

# # Now import JAX
# import jax
# jax.config.update('jax_platform_name', 'cpu')

# +
print("--- Start with python script", flush=True)
import os

# n_nodes = os.environ.get("SLURM_NNODES", None)
# if n_nodes is not None and int(n_nodes) == 1:
#     # https://docs.jax.dev/en/latest/gpu_performance_tips.html
#     os.environ.update({
#         "NCCL_LL128_BUFFSIZE": "-2",
#         "NCCL_LL_BUFFSIZE": "-2",
#         "NCCL_PROTO": "SIMPLE,LL,LL128",
#     })

import jax

os.environ['NETKET_EXPERIMENTAL_SHARDING'] = "1" 
# if jax.process_index() == 0:
print("NUMBER OF NODES = ", os.environ.get("SLURM_JOB_NUM_NODES", 1))
if os.environ.get("FINITET_DISTRIBUTED_INITIALIZED") == "1":
    # The local multi-GPU launcher initialized JAX before importing NetKet.
    print("JAX distributed already initialized by launcher", flush=True)
elif os.environ.get("SLURM_JOB_NUM_NODES", 1) == 1:
    if jax.process_index() == 0:
        print("SINGLE NODE DETECTED...", flush=True)
    os.environ['NETKET_EXPERIMENTAL_SHARDING'] = "1" 
elif "SLURM_NTASKS" in os.environ: 
    NTASKS = int(os.environ["SLURM_NTASKS"])
    # cannot call jax before initialize
    print("MULTIPLE NODES DETECTED", flush=True)
    print("NUMBER OF SLURM TASKS = ", NTASKS, flush=True)
    if NTASKS > 1:
        # if jax.process_index() == 0:
        print("INITIALIZE JAX DISTRIBUTED!", flush=True)
        jax.distributed.initialize()
        # jax.distributed.initialize(cluster_detection_method="mpi4py")
elif len(jax.local_devices()) > 1:
    if jax.process_index() == 0:
        print("Not running on slurm it seems, but still multiple local devices.", flush=True)
        # only shard if really necessary...
        # before importing netket!!!
        # WATCH OUT: DON'T SET THIS WITH MPI!!!
        print("SWITCH ON SHARDING...", flush=True)
    os.environ['NETKET_EXPERIMENTAL_SHARDING'] = "1" 


# Single-device CPU runs can disable NetKet sharding.
if os.environ.get("FINITET_DISABLE_SHARDING") == "1":
    os.environ["NETKET_EXPERIMENTAL_SHARDING"] = "0"


print(f"[rank={os.environ.get('SLURM_PROCID','?')}] "
      f"jax.process_index={jax.process_index()}, "
      f"process_count={jax.process_count()}, "
      f"local_devices={jax.local_device_count()}",
      flush=True)

# Always print this to verify correct setup
if jax.process_index() in [0, 1]:
    print(f"[{jax.process_index()}/{jax.process_count()}] devices:", jax.devices(), flush=True)
    print(f"[{jax.process_index()}/{jax.process_count()}] local devices:", jax.local_devices(), flush=True)
    print(f"I will be running a calculation among {jax.process_count()} tasks, "
        f"using a total of {len(jax.devices())} devices "
        f"({len(jax.local_devices())} per slurm task). "
        f"If this does not match your expected number of total devices, "
        f"something is misconfigured", flush=True)

# if jax.process_index() == 0:
#     print("print_environment_info ---")
#     jax.print_environment_info()
#     print("print_environment_info ---")

# they say it's better to always do this with more than 1 gpu:
# if n_nodes is None:
#     # we're on SLURM
#     pass
#     # jax.distributed.initialize(
#     #     coordinator_address="192.168.0.1:1234",
#     #     num_processes=32,
#     #     process_id=0
#     # )
# else:
#     jax.distributed.initialize()
# We recommend using one process per GPU and not one per node. 
# In some cases, this can speed up jitted computation. 
# The jax.distributed.initialize() API will automatically 
# understand that configuration when run under SLURM.


os.environ["NETKET_EXPERIMENTAL_FFT_AUTOCORRELATION"] = "1"


# REF: https://www.science.org/doi/epdf/10.1126/science.abe7165

import netket as nk
import netket.experimental as nkx
import scipy
import numpy as np
import jax.numpy as jnp
import copy
from functools import partial
import flax
import netket as nk

nk.config.netket_experimental_fft_autocorrelation = True

import numpy as np
import matplotlib.pyplot as plt
import json
import pickle

from netket import experimental as nkx
import argparse
from pathlib import Path
import netket
import jax
import netket.jax as nkjax

from netket.jax import sharding
from datetime import datetime

from fidelity.src.utils import copy_variational_state, printr, is_root_node
from fidelity.src.optimizer import minSR
from fidelity.src.logging import load_and_update_dynamics_json_logger, FidelityJsonLog

from src.operator import FermiHubbardJax
from src.utils import pytree_array_string
from src.gitinfo import get_git_info
from netket.optimizer.solver import cholesky

# jax.disable_jit(disable=True)
# jax.config.update('jax_log_compiles', True)
# jax.config.update('jax_disable_jit', True)

import warnings

# + editable=true slideshow={"slide_type": ""}
IS_HPC = False
import socket

printr("PREV_JOB_ID = ", os.environ.get("PREV_JOB_ID", None), flush=True)


macwords = ["staff-net", "Mac"]

# Batch and headless runs can disable local diagnostic plots and exact checks.
mymac = any(k in socket.gethostname() for k in macwords)
if os.environ.get("FINITET_DISABLE_LOCAL_DIAGNOSTICS") == "1":
    mymac = False

if jax.device_count() > 1:
    mymac = False

now = datetime.now() # current date and time
date_time = now.strftime("%y-%m-%d_%H-%M-%S")

if "SLURM_JOB_ID" in os.environ:
    jobid = os.getenv("SLURM_JOB_ID", date_time)
    # taskid = os.getenv("SLURM_PROCID", "")
    job_stamp =  f"{jobid}" 
elif 'JOB_NAME' in os.environ:
    job_stamp = os.environ['JOB_NAME']
else:
    warnings.warn("NO IDENTIFIER, LOOK INTO THIS: look for alternative of jobname.")
    job_stamp = "login"
mymac, job_stamp

# +
# use_mpi = mpi.n_nodes > 1
hostname = socket.gethostname()
printr("HOSTNAME = ", hostname)

printr("NETKET VERSION:", nk.__version__)
printr("JAX version:", jax.__version__)
printr("NUMPY version:", np.__version__)
git_info = get_git_info()
git_label = (git_info.get("branch", "X") + "->" + git_info.get("commit", "X")).strip()
printr("CODE version:", git_label)
printr("NETKET_EXPERIMENTAL_SHARDING = ", os.environ.get("NETKET_EXPERIMENTAL_SHARDING", None), flush=True)
printr("JAX DEVICE COUNT:", jax.device_count())
printr("JAX LOCAL DEVICE COUNT:", jax.local_device_count())

print("ALL LOCAL DEVICES:", jax.local_devices())
printr("BACKEND:", jax.default_backend())
printr("DEFAULT BACKEND:", jax.default_backend())
printr("MPICH_GPU_SUPPORT_ENABLED = ", os.environ.get("MPICH_GPU_SUPPORT_ENABLED", None), flush=True)

printr("NUMBER OF NODES = ", jax.device_count(), flush=True)
if jax.device_count() > 1 and jax.process_index() < 8: # dont print all, just a check
    print("NODE NUMBER = ", jax.process_index(), flush=True)
if "SLURM_NTASKS" in os.environ:
    printr("TOTAL NUMBER OF SLURM TASKS = ", os.environ["SLURM_NTASKS"], flush=True)
# -

# %load_ext autoreload
# %autoreload 2


# +
from dataclasses import dataclass, field
from omegaconf import OmegaConf
from typing import Optional
from fidelity.src.seed import derive_seed, state_seed_kwargs


@dataclass
class VMCConfig:
    V0: float | None = None # default is the same as Vt
    lr: float = 1e-2
    n_samples: int | None = None
    diag_shift: float = 1e-4
    ortho: bool = False
    n_iters: int = 1500
    use_sc: bool = False
    use_thf: bool = False
    load_gs: str | None = None

@dataclass
class ThermalConfig:
    Vt: float | None = 1.0
    beta: float = 1.0
    beta_final: float | None = None
    dt: float = 1e-1
    dt_Ic: float | None = None
    exact_dynamics: bool = False
    implicit: bool = True
    verbose: int = 1
    n_iters: int = 150
    n_iters_first: int | None = None
    l4_first_step_second_iters: int | None = None # optional budget for factor 1 at t=0
    diag_prob: float | None = None
    pa_swap_prob: float = 0.01 # L4 spinless diagnostic: 0 recovers the two-rule mixture probabilities
    compress: bool = False
    lr: float = 3e-2
    l4_fig1c_first_pct: float | None = None # optional L4 Hubbard work schedule
    l4_fig1a_schedule: bool = False # recorded L4 spinless projection schedule
    l4_constant_schedule: bool = False # opt-in: constant lr/shift only in L4 spinless work stage
    l4_historical_warmup: bool = False # opt-in target and state burn-in cycles
    l4_long_chain_warmup: bool = False # opt-in: one long sample instead of repeated samples
    l4_rollback_warmups: int | None = None # opt-in: resampling rounds after a rejected update
    l4_historical_projection_settings: bool = False # opt-in: later L4 iteration counts and cooling shift
    l4_initial_prefac_reset: bool = False # opt-in: perturb only the first loaded L4 work state
    projection_convergence_reset: bool = False # opt-in: fresh stopping history per factor
    log_weight_diagnostics: bool = False # opt-in: log weight concentration and clipping counts
    n_samples_obs: int | None = None
    diag_shift: float = 1e-3
    block_sr: bool = False
    prefac_nmf: float = 1e-1
    load_chpt: Optional[str] = None
    load_chpt2: Optional[str] = None
    chpt_tmax: float | None = None
    load_comp: Optional[str] = None
    n_iters_comp: int | None = 2500
    reestimate_bt: bool = True
    ncut: float | None = None
    clip: float | None = None
    imp_y_psi: bool = False
    minsr_method: int | str = 5
    momentum: float | None = None #0.9
    adaptive: float | None = None #0.999
    proj_reg: float | None = None
    reuse_dthetadt: bool = False
    save_info: bool = True
    sep_init: bool = False
    sep_init_n_iters: int = 50
    sep_init_optimizer: str = 'legacy' # optimizer for separate initialization
    restore_best_init: bool = False # experimental: restore lowest observed initialization loss
    restore_last_accepted_init: bool = False # experimental: discard unevaluated last proposal
    imp_sampling: bool = False
    imp_sampling_beta: float = 0.5
    imp_sampling_pow: float = 1.0
    dump_samples_every_beta: float | None = None
    n_samples_dump: int | None = 0
    save_uchpt_every: int | None = 10 # save every x time steps...
    target_infidelity: float | None = None
    tre_order: int = 2
    resample_y_every: int = 1
    solver: str | None = None
    blur: float | None = None
    
@dataclass
class ModelConfig:
    n_samples: int = 1024
    n_chains: int = 256
    n_discard: int = 4
    sweep_fac: int = 3
    name: str = 'lastv3'
    optimized: bool = True
    n_layers: int = 1
    n_hidden_dim: int = 8
    n_hidden_fermions: int | None = None
    n_heads: int = 2
    n_layers_orbs: int = 1
    small_det: bool = True
    n_det: int = 1
    n_per_orb: int = 8
    chunk_size: Optional[int] = None
    chunk_size_bwd: Optional[int] = None
    use_bf: bool = True
    use_j: bool = True
    use_site_exch: bool = False
    use_vit: bool = True
    transl_inv: bool = False
    use_qk: bool = False
    new_jast: bool = True
    use_edge_int: bool = True


@dataclass
class ExperimentConfig:
    seed: int | None = None  # None retains NetKet's entropy-based defaults
    Lx: int = 4
    Ly: int = 1
    spinless: bool = False
    beta0: float | None = None # default same
    fullsum: bool = False
    exact_mc: bool = False
    # look at the spinless case only for now
    n_per_spin: int | None = None # half filling default
    exp_name: str|None = None
    folder: str = "."
    ignore_warnings: bool = False
    force_restart: bool = False
    calc_hoppings: bool = False # expensive if developing
    model: ModelConfig = field(default_factory=ModelConfig)
    vmc: VMCConfig = field(default_factory=VMCConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    previous_job_id: str | int | None = None
    single_precision: bool = False

cfg = ExperimentConfig()
cfg = OmegaConf.create(cfg)
cfg

import sys
printr("COMMAND:", " ".join(sys.argv), flush=True)


# +
def is_notebook():
    try:
        __IPYTHON__
        _in_ipython_session = True
    except NameError:
        _in_ipython_session = False
    return _in_ipython_session

if is_notebook():
    # this is in case we want to reset things in a notebook
    cfg_nbk = ExperimentConfig()
    cfg_nbk = OmegaConf.create(cfg_nbk)
    cfg_nbk.Lx = 4
    cfg_nbk.Ly = 1
    cfg_nbk.n_per_spin = 2
    cfg_nbk.model.n_det=1
    # cfg_nbk.fullsum = True
    cfg_nbk.model.n_discard=6
    cfg_nbk.model.optimized = True
    cfg_nbk.spinless=False
    cfg_nbk.thermal.prefac_nmf = 1e-1
    cfg_nbk.force_restart=False
    cfg_nbk.vmc.V0 = 6.5
    cfg_nbk.model.chunk_size=16
    cfg_nbk.model.chunk_size_bwd=32
    cfg_nbk.model.n_samples=1024
    cfg_nbk.model.use_bf=True
    cfg_nbk.model.use_j=True
    cfg_nbk.model.small_det = True
    cfg_nbk.model.use_qk = True
    cfg_nbk.model.name = "lastv3"
    cfg_nbk.thermal.Vt = 2.0 #6.5
    cfg_nbk.thermal.exact_dynamics = False
    cfg_nbk.beta0 = 0.2 #1.0
    cfg_nbk.vmc.n_iters=500
    cfg_nbk.vmc.use_sc = False
    cfg_nbk.vmc.use_thf = True
    cfg_nbk.thermal.imp_y_psi = False
    cfg_nbk.thermal.beta = 1.0
    cfg_nbk.thermal.sep_init=True
    # cfg_nbk.thermal.ncut = 5
    cfg_nbk.thermal.beta_final = 2.0
    cfg_nbk.thermal.implicit = True
    cfg_nbk.thermal.n_iters = 5
    cfg_nbk.thermal.momentum = 0.9
    cfg_nbk.thermal.adaptive = 0.999
    cfg_nbk.thermal.n_iters_first = 5
    cfg_nbk.thermal.lr = 2e-2
    # cfg_nbk.thermal.dt_Ic = 1e-4
    cfg_nbk.thermal.clip = None #1e-9
    cfg_nbk.thermal.compress = False
    cfg_nbk.thermal.minsr_method=5
    # cfg_nbk.thermal.momentum=0.8
    cfg_nbk.thermal.reuse_dthetadt=False
    cfg_nbk.model.use_site_exch = True
    cfg_nbk.thermal.diag_prob = 0.2
    cfg_nbk.thermal.imp_sampling = False
    cfg_nbk.thermal.target_infidelity=1e-2
    cfg_nbk.thermal.save_uchpt_every = 1
    cfg_nbk.thermal.resample_y_every = 3
    # cfg_nbk.thermal.load_comp = "runs/thermal/tf_L4x1_N2x2_V6.5x6.5_s1_login/v0_comp.mpack"
    cfg_nbk.vmc.ortho = False
    cfg_nbk.previous_job_id = "login"
    
    
    cfg_nbk.thermal.verbose = 2
    # cfg_nbk.thermal.load_chpt = "runs/thermal/tf_L4x1_N2x2_V0.5x0.5_s1_login"
    # cfg_nbk.spinless = False
    cfg = OmegaConf.merge(cfg, cfg_nbk)
else:
    # this is when we want to pass things from a cli
    cfg_cli = OmegaConf.from_cli()
    if os.environ.get("PREV_JOB_ID", None) is not None:
        previous_job_id = int(os.environ["PREV_JOB_ID"])
        if previous_job_id != 0:
            cfg_cli.previous_job_id = previous_job_id
    printr("CLI INPUT:")
    printr(OmegaConf.to_yaml(cfg_cli))
    cfg = OmegaConf.merge(cfg, cfg_cli)
# -

if cfg.ignore_warnings:
    import warnings
    warnings.filterwarnings('ignore')

printr("="*100)
printr("FULL INPUT:")
printr(OmegaConf.to_yaml(cfg))
printr("="*100)

model_cfg = cfg.model
vmc_cfg = cfg.vmc
th_cfg = cfg.thermal
if model_cfg.name != 'lastv3' or not model_cfg.optimized:
    raise ValueError("The supported model is lastv3 with model.optimized=True")
from src.l4_schedule import validate_l4_schedule, validate_l4_second_iterations, validate_l4_sampling_controls
if th_cfg.l4_fig1c_first_pct is not None:
    if (th_cfg.l4_fig1c_first_pct not in (0.3, 0.4) or (cfg.Lx, cfg.Ly) != (4, 4)
            or cfg.spinless or not th_cfg.implicit or th_cfg.exact_dynamics
            or cfg.fullsum or not th_cfg.imp_sampling or th_cfg.l4_fig1a_schedule
            or th_cfg.l4_constant_schedule or th_cfg.l4_historical_projection_settings):
        raise ValueError("l4_fig1c_first_pct requires sampled L4 spinful importance dynamics")
validate_l4_schedule(th_cfg.l4_fig1a_schedule, cfg.Lx, cfg.Ly, cfg.spinless,
                     th_cfg.implicit, th_cfg.exact_dynamics)
if th_cfg.l4_fig1a_schedule and (th_cfg.imp_sampling or th_cfg.l4_constant_schedule or th_cfg.l4_historical_projection_settings):
    raise ValueError("l4_fig1a_schedule requires unweighted sampling and no conflicting schedule options")
validate_l4_schedule(th_cfg.l4_constant_schedule, cfg.Lx, cfg.Ly, cfg.spinless,
                     th_cfg.implicit, th_cfg.exact_dynamics)
validate_l4_schedule(th_cfg.l4_historical_warmup, cfg.Lx, cfg.Ly, cfg.spinless,
                     th_cfg.implicit, th_cfg.exact_dynamics)
validate_l4_schedule(th_cfg.l4_historical_projection_settings, cfg.Lx, cfg.Ly, cfg.spinless,
                     th_cfg.implicit, th_cfg.exact_dynamics)
validate_l4_sampling_controls(th_cfg.l4_long_chain_warmup, th_cfg.l4_rollback_warmups,
    cfg.Lx, cfg.Ly, cfg.spinless, th_cfg.implicit, th_cfg.exact_dynamics, cfg.fullsum,
    th_cfg.imp_sampling, th_cfg.imp_y_psi, th_cfg.blur, th_cfg.l4_historical_warmup)
validate_l4_second_iterations(th_cfg.l4_first_step_second_iters, cfg.Lx, cfg.Ly,
    cfg.spinless, th_cfg.implicit, th_cfg.exact_dynamics, th_cfg.compress, th_cfg.tre_order)
from src.l4_initial_prefactor import validate_l4_initial_prefactor
validate_l4_initial_prefactor(th_cfg.l4_initial_prefac_reset, cfg.Lx, cfg.Ly,
    cfg.spinless, th_cfg.implicit, th_cfg.exact_dynamics, cfg.fullsum,
    th_cfg.load_comp, th_cfg.sep_init, th_cfg.compress, cfg.previous_job_id,
    th_cfg.reuse_dthetadt, th_cfg.load_chpt, th_cfg.load_chpt2, cfg.force_restart,
    th_cfg.prefac_nmf)
if th_cfg.sep_init_optimizer not in ('legacy', 'scheduled_sgd'):
    raise ValueError('thermal.sep_init_optimizer must be legacy or scheduled_sgd')
if th_cfg.sep_init_optimizer != 'legacy' and not th_cfg.sep_init:
    raise ValueError('thermal.sep_init_optimizer requires thermal.sep_init=True')
if th_cfg.sep_init_optimizer != 'legacy' and cfg.previous_job_id is not None:
    raise ValueError('thermal.sep_init_optimizer is unavailable when initialization is skipped on restart')
from src.sampler_probabilities import doubled_exchange_probabilities, validate_pa_swap_scope
validate_pa_swap_scope(th_cfg.pa_swap_prob, cfg.spinless, cfg.Lx, cfg.Ly, th_cfg.diag_prob)
if th_cfg.restore_best_init and not th_cfg.sep_init:
    raise ValueError("thermal.restore_best_init requires thermal.sep_init=True")
if th_cfg.restore_best_init and cfg.previous_job_id is not None:
    raise ValueError("thermal.restore_best_init is unavailable when initialization is skipped on restart")
if th_cfg.restore_last_accepted_init and (not th_cfg.sep_init or cfg.previous_job_id is not None):
    raise ValueError("thermal.restore_last_accepted_init requires a fresh separate initialization")
if th_cfg.restore_best_init and th_cfg.restore_last_accepted_init:
    raise ValueError("Choose at most one separate initialization restoration policy")
if str(th_cfg.minsr_method) != '5':
    raise ValueError('Only the current NTK minSR method 5 is supported')

if th_cfg.implicit and not th_cfg.exact_dynamics:
    from fidelity.src.propagator.tre import COEFFS as _tre_coefficients
    if th_cfg.tre_order not in range(1, len(_tre_coefficients)):
        raise ValueError(
            f'thermal.tre_order must be between 1 and {len(_tre_coefficients) - 1}; '
            'order 0 would advance time without evolving the state'
        )

if cfg.fullsum and th_cfg.imp_sampling:
    raise ValueError("fullsum=True enumerates all states; set thermal.imp_sampling=False")
if th_cfg.blur is not None and not 0.0 <= th_cfg.blur <= 1.0:
    raise ValueError("thermal.blur must be between 0 and 1")
if th_cfg.blur is not None and cfg.fullsum:
    raise ValueError("thermal.blur requires Monte Carlo sampling; set fullsum=False")
if th_cfg.blur is not None and th_cfg.imp_sampling:
    raise ValueError("thermal.blur cannot be combined with thermal.imp_sampling")
if cfg.fullsum and cfg.exact_mc:
    raise ValueError("Choose either fullsum=True or exact_mc=True, not both")

Lx = cfg.Lx
Ly = cfg.Ly
Vt = th_cfg.Vt
V0 = vmc_cfg.V0
spinless = cfg.spinless
if V0 is None:
    V0 = Vt
beta = th_cfg.beta
beta0 = cfg.beta0
beta_final = cfg.thermal.beta_final
do_work_op = True
if beta0 is None:
    printr("Initial state at same temperature")
    beta0 = beta
elif np.isclose(beta0, 0):
    do_work_op = False
    printr("NOT DOING WORK OPERATOR")
else:
    printr("Prepare initial thermal state at different temperature")

# + editable=true slideshow={"slide_type": ""}
# create the graph our fermions can hop on
# g = nk.graph.Hypercube(length=L, n_dim=D, pbc=True)
if Lx == 1:
    g = nk.graph.Chain(Ly, pbc=True)
elif Ly == 1:
    g = nk.graph.Chain(Lx, pbc=True)
else:
    g = nk.graph.Grid((Lx, Ly), pbc=True)
n_sites = g.n_nodes

if cfg.n_per_spin is not None:
    Nf = cfg.n_per_spin
else:
    Nf = n_sites//2

if spinless:
    hi = nk.hilbert.SpinOrbitalFermions(n_sites, n_fermions=Nf)
else:
    constraint = None
    hi = nk.hilbert.SpinOrbitalFermions(n_sites, s=1/2, n_fermions_per_spin=(Nf,Nf), constraint=constraint)
    
def exact_finite_T_energy(ham, beta):
    w = nk.exact.full_ed(ham, compute_eigenvectors=False)
    log_probs = -beta*w
    log_probs -= nk.jax.logsumexp_cplx(log_probs)
    return jnp.sum(w*jnp.exp(log_probs))

printr("V0, Vt = ", V0, Vt)
if spinless:
    ham_0 = FermiHubbardJax(hi, g, t=1, U=None, V=V0)
    ham_t = FermiHubbardJax(hi, g, t=1, U=None, V=Vt)
else:
    ham_0 = FermiHubbardJax(hi, g, t=1, U=V0, V=None)
    ham_t = FermiHubbardJax(hi, g, t=1, U=Vt, V=None)

printr(hi)

# +
_N_str = "x".join([str(x) for x in hi.n_fermions_per_spin])
# cleaning up a bit for the strings

def make_exp_name(job_stamp, exp_name=None):
    if exp_name is None:
        hasspin = int(not spinless)
        exp_name = f"tf_L{Lx}x{Ly}_N{_N_str}_V{V0}x{Vt}_s{hasspin}"
        exp_name += f"_{job_stamp}"
    exp_folder = os.path.join(cfg.folder, "runs/thermal", exp_name)
    return exp_name, exp_folder

exp_name, exp_folder = make_exp_name(job_stamp, exp_name=cfg.exp_name)
printr("exp_name = ", exp_name, flush=True)
Path(exp_folder).mkdir(parents=True, exist_ok=True)

cfg_filepath = os.path.join(exp_folder, "config.yaml")
printr("Save config file", cfg_filepath, flush=True)
if is_root_node():
    with open(cfg_filepath, 'w') as fp:
        OmegaConf.save(config=cfg, f=fp.name)
printr("Done saving", flush=True)

prev_exp_name, prev_exp_folder = None, None
if cfg.previous_job_id is not None:
    prev_exp_name, prev_exp_folder = make_exp_name(cfg.previous_job_id, exp_name=None)

# check if the previous one was actually finished succesfully
if not cfg.force_restart and cfg.previous_job_id is not None:
    if os.path.isfile(os.path.join(prev_exp_folder, "finished.yaml")) and not mymac:
        printr("We had already finished last time, so stop here...")
        exit()
    else:
        # otherwise we copy everything from the previous one
        import shutil
        printr("Copying all documents from previous run into the current one (!!!)...", flush=True)
        # shutil.copytree("/a/b/c", "/x/y/z", dirs_exist_ok=True)
        if is_root_node():
            print("From:", prev_exp_folder)
            print("To:", exp_folder)
            if os.path.exists(prev_exp_folder) and prev_exp_folder != exp_folder:
                shutil.copytree(prev_exp_folder, exp_folder, dirs_exist_ok=True)  # Fine


exp_name
# -

# # Initial state at finite temperature

# +
# import netket.experimental as nkx

tmp = None # random to fill in

# # since the hilbert basis is a set of occupation numbers, we can take a general RBM
# # we take complex parameters, since it learns sign structures more easily, and for even fermion number, the wave function might be complex
# # if args.restricted:

# ma = nk.models.Slater2nd(hi, param_dtype=complex, restricted=False, generalized=True)
# if cfg.fullsum:
#     vs = nk.vqs.FullSumState(hi, ma)
# else:
#     # this handles spin by itself
#     sa = nk.sampler.MetropolisFermionHop(hi, graph=g, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hi.size*model_cfg.sweep_fac)))
#     vs = nk.vqs.MCState(sa, ma, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size)

# # we will use sgd with Stochastic Reconfiguration
# opt = nk.optimizer.Sgd(learning_rate=vmc_cfg.lr)
# sr = nk.optimizer.SR(diag_shift=1e-4, holomorphic=True)

# gs = nk.driver.VMC(ham_0, opt, variational_state=vs, preconditioner=sr)
# gs

# +
from src.operator.meanfield import fermi_hubbard_mf, tv_hubbard_mf, MFFermionHamiltonian2ndJax
from src.operator.meanfield import get_hubbard_mf as get_hubbard_mf_gs
from src.operator.meanfield_ft_direct import get_hubbard_mf as get_hubbard_mf_ft

if cfg.vmc.use_thf:
    printr("Using finite T hf, so switching to slater-condon for now ( beta = ", beta0, ")", flush=True)
    cfg.vmc.use_sc = True # didn't implement other case
    if cfg.spinless:
        mf_init_fn, mf_kappa_fn, mf_energy_fn = get_hubbard_mf_ft(hi, g, t=1.0, V=V0, beta=beta0)
    else:
        mf_init_fn, mf_kappa_fn, mf_energy_fn = get_hubbard_mf_ft(hi, g, t=1.0, U=V0, beta=beta0)
else:
    if cfg.spinless:
        mf_init_fn, mf_kappa_fn, mf_energy_fn = get_hubbard_mf_gs(hi, g, t=1.0, V=V0)
    else:
        mf_init_fn, mf_kappa_fn, mf_energy_fn = get_hubbard_mf_gs(hi, g, t=1.0, U=V0, restricted=False, generalized=False)

# mf_init_fn, mf_kappa_fn, mf_energy_fn = tv_hubbard_mf(hi, g, t=args.t0, V=args.V0)
# else:
#     mf_init_fn, mf_kappa_fn, mf_energy_fn = fermi_hubbard_mf(hi, g, t=args.t0, U=args.U0, restricted=args.restricted)

# +
# going from dumb netket convention to mine
# if args.restricted:
#     x0 = gs.state.parameters["M"].T
# else:
#     if ma.generalized:
#         x0 = gs.state.parameters["M"].T
#     else:
#         x0 = jnp.concatenate([gs.state.parameters[f"M_{i}"].T for i in range(hi.n_spin_subsectors)], axis=0)

# always dump some samples when we're done
@partial(jax.jit, static_argnames=("apply_fun", "chunk_size"))
def chunk_evaluate(apply_fun, variables, x, chunk_size=None):
    x = x.reshape(-1, x.shape[-1])
    afun = partial(apply_fun, variables)
    return nk.jax.apply_chunked(afun, chunk_size=chunk_size)(x)

def dump_samples(beta, folder, n_samples=th_cfg.n_samples_dump, save_params=True):
    from flax import serialization
    from netket.jax.sharding import extract_replicated
    if n_samples is None or n_samples == 0:
        return
    os.makedirs(folder, exist_ok=True)
    if hasattr(vs, "samples"): 
        printr("DUMP SAMPLES...", n_samples, flush=True)   
        if n_samples < vs.n_samples or n_samples % vs.n_samples:
            raise ValueError(
                f"n_samples_dump={n_samples} must be a positive multiple of "
                f"the current state's n_samples={vs.n_samples}; otherwise the "
                "snapshot would contain a different number of samples"
            )
        if n_samples != vs.n_samples:
            s = []
            n = n_samples // vs.n_samples
            for i in range(n):
                if i > 0:
                    vs.reset()
                s.append(vs.samples)
            s = jnp.concatenate(s, axis=-2)
            # s = vs.sample(n_samples=n_samples)

            # vs.reset()
        else:
            s = vs.samples
        s = s.reshape(-1, s.shape[-1])
        s = jnp.rint(s).astype(jnp.int8)
        # lv = vs.log_value(s)
        lv = chunk_evaluate(vs._apply_fun, vs.variables, s, chunk_size=vs.chunk_size)
        s = (s == 1) # bool (make it lighter)
        filename = os.path.join(folder, f"samples_t{beta:.5f}.npz")
        if is_root_node() and os.path.exists(filename):
            printr("WARNING: overwriting an existing snapshot at this beta:", filename, flush=True)
        printr("Dumping samples at beta = ", beta, " to file ", filename, flush=True)
        from netket.jax.sharding import gather as _gather
        # using numpy should bring all back to root node...
        def _gather_tensor(x):
            # return jax.experimental.multihost_utils.process_allgather(x)
            return _gather(x)
        s = np.asarray(_gather_tensor(s))
        lv = np.asarray(_gather_tensor(lv))
        
        if is_root_node():
            np.savez(filename, samples=s, log_value=lv, beta=beta)
            
        if hasattr(vs.sampler_state, "acceptance"):
            printr("Acceptance = ", vs.sampler_state.acceptance, flush=True)
            
    if save_params:
        filename = os.path.join(folder, f"params_t{beta:.5f}.mpack")
        printr("Writing params to filename = ", filename)
        
        # Important: extract replicated variables before root node check
        binary_data = serialization.to_bytes(
            extract_replicated(vs.parameters)
        )
        
        if is_root_node():
            with open(filename, 'wb') as f:
                f.write((f"code version: {git_label}\n").encode())            
                f.write((f"netket version: {nk.__version__}\n").encode())
                f.write((f"jax version: {jax.__version__}\n").encode())
                f.write((json.dumps(git_info, indent=4) + "\n").encode())
                f.write(("---\n").encode())
                hyperparam_str = json.dumps(OmegaConf.to_yaml(cfg))
                f.write((hyperparam_str + "\n").encode())
                f.write(("======\n").encode())
                f.write(binary_data)
            printr("Done writing file.")

# @partial(jax.jit, static_argnames=("use_jnp",))
def variable_transformation(parameters, use_jnp=True):
    """ 
        Netket's parameters are (n_sites, n_fermions), while I need the transpose 
        More generally, brings vs.parameters in the mf_energy input expectation
    """
    # works also for spinless!
    if vmc_cfg.use_thf:
        """ In this case we actually stay in the same convention... """
        x0 = []
        for i in range(len(parameters)):
            k = f"thf_matrix_{i}"
            mat = parameters.get(k, None)
            if mat is None:
                k += "_reim"
                mat = parameters.get(k, None)   
                assert mat is not None
                mat = mat @ jnp.array([1, 1j])
            x0.append(mat) # to (n_sites, n_fermions) in this implementation...
        # for i in range(len(parameters) // 2):
        #     k = f"thf_matrix_{i}"
        #     mat = parameters.get(k, None)
        #     if mat is None:
        #         k += "_reim"
        #         mat = parameters.get(k, None)   
        #         assert mat is not None
        #         mat = mat @ jnp.array([1, 1j])
        #     x0.append(mat.T) # to (n_fermions, n_sites)
        # x0 = jnp.concatenate(x0, axis=0)
    else:
        if vmc_cfg.ortho:
            x0 = []
            # implementation for UHF!
            for i, nf in enumerate(hi.n_fermions_per_spin):
                Hflat = parameters[f"Hflat_{i}"]
                M = flat_hermitian_to_unitary(Hflat, gs.state.hilbert.n_orbitals, use_jnp=use_jnp)
                x0.append(M[:,:nf])
            x0 = jnp.concatenate(x0, axis=-1)
            # going from netket convention to mine
            x0 = x0.T
        else:
            # if args.restricted:
            #     x0 = gs.state.parameters["M"].T
            # else:
            #     if ma.generalized:
            #         x0 = gs.state.parameters["M"].T
            #     else:
            #         x0 = jnp.concatenate([gs.state.parameters[f"M_{i}"].T for i in range(hi.n_spin_subsectors)], axis=0)
            # watch out for imaginary axis now (!!!)
            x0 = jnp.concatenate([
                (parameters[f"M_{i}"] @ jnp.array([1, 1j])).T for i in range(hi.n_spin_subsectors)
            ], axis=0)
        assert x0.shape == (hi.n_fermions, hi.n_orbitals), f"got shape = {x0.shape}"
    return x0


# -

g.positions.shape


def initialize_pattern(hi, parameters, stddev=1e-2):
    s = np.arange(hi.n_spin_subsectors)
    a = (np.rint(g.positions).astype(np.int64).sum(axis=-1)[:,None] % 2 == s)
    a = a.astype(int)
    a = a.reshape(Lx, Ly, hi.n_spin_subsectors)
    a = np.moveaxis(a, -1, 0).reshape(a.shape[0], -1)
    # shape = (n_spin, Lx, Ly)

    M = []
    for i, (ai, nf) in enumerate(zip(a, hi.n_fermions_per_spin)):
        idxs = np.where(ai == 1)[0]
        b = np.zeros((nf, hi.n_orbitals), dtype=int)
        b[np.arange(ai.sum()), idxs] = 1
        M.append(b.T)
    a = np.stack(M, axis=0)
    
    key = nk.jax.PRNGKey(derive_seed(cfg.seed, "physical-mf/pattern"))
    a = a[...,None] + stddev*jax.random.normal(key, shape=(*a.shape,2))

    for k, v in parameters.items():
        assert k.startswith("M_"), f"{k}"
        i = int(k.replace("M_", ""))
        ai = a[i]
        
        assert parameters[k].shape == ai.shape, f"{parameters[k].shape} vs {ai.shape}"
        parameters[k] = a[i].astype(v.dtype)
    return parameters


from src.sampler.initialization import initialize_diagonal_samples, initialize_physical_samples

# +
import netket.experimental as nkx
from src.models import Slater2ndOrtho
from src.models import Slater2ndNonOrtho
from src.operator.meanfield_ft_direct import THFModel
from src.models.ortho_slater import flat_hermitian_to_unitary, n_flat_params
from fidelity.src.driver import VMC_SRt
from src.sampler import MetropolisFermionSpinExchange, MetropolisFermionSiteExchange

# since the hilbert basis is a set of occupation numbers, we can take a general RBM
# we take complex parameters, since it learns sign structures more easily, and for even fermion number, the wave function might be complex
# if args.restricted:


if vmc_cfg.use_thf:
    ma = THFModel(hi, mf_init_fn, param_dtype=jnp.float64)
else:    
    if vmc_cfg.ortho:
        printr("Using ortho slater")
        ma = Slater2ndOrtho(hi, param_dtype=jnp.float64, restricted=False, generalized=False) # only UHF works (not GHF) for now
    else:
        ma = Slater2ndNonOrtho(hi, param_dtype=jnp.float64, restricted=False, generalized=False) # only UHF works (not GHF) for now
    
if cfg.fullsum:
    vs = nk.vqs.FullSumState(hi, ma, **state_seed_kwargs(cfg.seed, "physical-mf", sampled=False))
else:
    if cfg.exact_mc:
        sa = nk.sampler.ExactSampler(hi)
    else:
        # this handles spin by itself
        # sa = MetropolisFermionHopExchange(hi, graph=g, p_exch=0.5, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hi.size*model_cfg.sweep_fac)))
        sa = nk.sampler.MetropolisFermionHop(hi, graph=g, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hi.size*model_cfg.sweep_fac)))
    vs = nk.vqs.MCState(sa, ma, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size, **state_seed_kwargs(cfg.seed, "physical-mf", sampled=True))
    if not vmc_cfg.use_thf:
        vs.parameters = initialize_pattern(hi, vs.parameters)
    # Copying the physical spinless halves breaks its fixed particle number.
    vs = initialize_physical_samples(vs)
vs.parameters

printr("Number of parameters in slater = n_parameters=", vs.n_parameters, flush=True)
if hasattr(vs, "samples"):
    printr("Number of samples = ", vs.n_samples, flush=True)
if vmc_cfg.use_sc:
    # slater condon approach
    # we have it available!
    from src import SlaterCondonDriver
    import optax
    printr("Use Slater-Condon rules", flush=True)
    opt = nk.optimizer.Adam(vmc_cfg.lr)
    gs = SlaterCondonDriver(vs, energy_fn=mf_energy_fn, variable_transformation=variable_transformation, optimizer=opt, use_hessian=False)
else:
    # we will use sgd with Stochastic Reconfiguration
    import optax
    n_iters = vmc_cfg.n_iters
    div_factor = 100
    lr_schedule = optax.schedules.cosine_onecycle_schedule(n_iters, vmc_cfg.lr, pct_start=0.3, div_factor = div_factor, final_div_factor=10/div_factor)

    opt = nk.optimizer.Sgd(learning_rate=lr_schedule)
    if hasattr(vs, "samples") and vs.n_parameters >= vs.n_samples:
        printr("Using minSR for vmc", flush=True)
        gs = VMC_SRt(
            ham_0,
            opt,
            diag_shift=vmc_cfg.diag_shift,
            variational_state=vs,
            use_ntk=True, # faster without
        )     
        printr("VMC_SRt = ", gs, flush=True)   
    else:
        printr("Using SR for vmc", flush=True)
        qgt = nk.optimizer.qgt.QGTJacobianDense
        # from fidelity.src.optimizer import smooth_svd
        # solver = partial(smooth_svd, acond=vmc_cfg.diag_shift, rcond=1e-10)
        # sr = nk.optimizer.SR(qgt, solver=solver, holomorphic=False, diag_shift=0)
        # gs = nk.driver.VMC(ham_0, opt, variational_state=vs, preconditioner=sr)
        sr = nk.optimizer.SR(qgt, diag_shift=vmc_cfg.diag_shift, holomorphic=False)
        gs = nk.driver.VMC(ham_0, opt, variational_state=vs, preconditioner=sr)
gs


# + editable=true slideshow={"slide_type": ""}
# now run the optimization
# first step will take longer in order to compile
vmc_log_path = os.path.join(exp_folder, "vmc")

do_vmc = True
# for now we don't have a way to restart vmc
if cfg.previous_job_id is not None:
    if vmc_cfg.load_gs is None:
        # don't overwrite
        vmc_cfg.load_gs = os.path.join(prev_exp_folder, "v0.mpack")

if not cfg.force_restart and vmc_cfg.load_gs is not None:
    printr("Check if we have some load_gs if requested", flush=True)
    if not os.path.exists(vmc_cfg.load_gs):
        printr("GS not found in load_gs = ", vmc_cfg.load_gs, flush=True)
        if cfg.previous_job_id is not None:
            raise ValueError("COULDN'T LOAD GS FROM PREVIOUS JOB")
    else:
        # fname_v0 = os.path.join(exp_folder, "v0.mpack")
        fname_v0 = vmc_cfg.load_gs
        printr("Loading model from:", fname_v0)
        with open(fname_v0, 'rb') as file:
            vs.variables = flax.serialization.from_bytes(vs.variables, file.read())
            
        # let's be sure they are on the gpus
        @jax.jit
        def _jnp_jit(v):
            return jax.tree.map(jnp.array, v)
        vs.variables = _jnp_jit(vs.variables)
        
        # variables are on all processes, so OK    
            
        if hasattr(vs, "samples"):
            printr("running hot", flush=True)
            for _ in range(4): # run hot
                vs.samples
                vs.reset()
        do_vmc = False
elif th_cfg.load_comp is not None:
    printr("Skip vmc due to comp provided")
    do_vmc = False
else:
    printr("Forcing vmc restart or no load_gs found", flush=True)
    

# fname_v0 = os.path.join(exp_folder, "v0.mpack")
# print_mpi("Search for existing vmc in", os.path.exists(fname_v0), fname_v0, flush=True)
# # if not args.force_restart and os.path.exists(fname_v0):
#     print_mpi("FOUND EXISTING VMC RESULT:", fname_v0, flush=True)
#     print_mpi("Loading model from:", fname_v0)
#     with open(fname_v0, 'rb') as file:
#         vs.variables = flax.serialization.from_bytes(vs.variables, file.read())
#     if hasattr(vs, "samples"):
#         print_mpi("running hot")
#         for _ in range(4): # run hot
#             vs.samples
#             vs.reset()

if do_vmc:
    if vmc_cfg.n_samples is not None:
        printr("Changing number of samples", flush=True)
        vs.n_samples = vmc_cfg.n_samples    
    printr("Start running Mean-Field VMC...", flush=True)
    logger_vmc = FidelityJsonLog(vmc_log_path, autoflush_cost=0)

    # print_mpi("Showing sharding info", flush=True)
    # if hasattr(vs, "samples"):
    #     jax.debug.visualize_array_sharding(vs.samples.reshape(-1, hi.size))

    # in this case we start from the mean field determined by the ground state of the problem, so we need to first find the ground state
    # with nk.utils.timing.Timer() as vmc_timer_obj:
    gs.run(vmc_cfg.n_iters, out=logger_vmc)
    # print_mpi("VMC timing:\n", vmc_timer_obj, flush=True)
    printr("Done running Mean-Field VMC", flush=True)
    printr("Result = ", gs._loss_stats, flush=True)
    printr("Changing back number of samples", flush=True)
    vs.n_samples = model_cfg.n_samples

if vmc_cfg.use_sc and do_vmc:
    if hasattr(vs, "samples"):
        for _ in range(2):
            vs.samples
            vs.reset()

# +
# from src.operator.meanfield import _orthonormalize_orbitals, _pad_to_shape

# phi = variable_transformation(vs.parameters, use_jnp=True) # my convention: rows = mu
# print_mpi(phi.shape)
# print_mpi(mf_energy_fn(phi), gs._loss_stats)
# def _pad(x):
#     return _pad_to_shape(x, (hi.n_fermions, hi.n_orbitals))
# # if hi.n_spin_subsectors > 1:
# phi = jnp.split(phi, hi.n_fermions_per_spin[:-1], axis=0)
# phi = jax.tree.map(_orthonormalize_orbitals, phi)
# # phi = jax.tree.map(_pad, phi)
# phi = jnp.stack(phi, axis=0)
# # phi = jax.scipy.linalg.block_diag(*phi)

# print_mpi(phi.shape, "make kappa")
# kappa, Eshift = mf_kappa_fn(phi)
# print_mpi("kappa = ", kappa.shape, phi.shape)
# phi = jax.scipy.linalg.block_diag(*phi)
# kappa = jax.scipy.linalg.block_diag(*kappa)
# print_mpi("FLAT", phi.shape, kappa.shape)

# # plt.matshow(np.abs(phi)**2)
# # plt.show()
# S = phi.conj() @ phi.T
# print_mpi(np.diag(S))
# # im = plt.matshow(np.abs(S))
# # plt.colorbar(im)
# # plt.show()

# print_mpi(S.shape, kappa.shape)
# H = phi.conj() @ kappa @ phi.T
# print_mpi(H.shape)
# H.trace() + Eshift

# +
# import scipy
# E = scipy.linalg.eigh(H, b=S, eigvals_only=True)
# E.sum() + Eshift

# +
# from src.condon_slater_driver import compute_hessian

# H = compute_hessian(gs.energy_fn, vs.parameters)

# Hdiag = jax.numpy.linalg.eigh(H)[0]
# print_mpi(np.all(Hdiag)>=0)
# plt.scatter(np.arange(Hdiag.size), Hdiag)
# plt.show()

# im = plt.matshow(H)
# print_mpi(np.allclose(H, H.T))
# plt.colorbar(im)
# plt.show()

# +
# from fidelity.src.utils import copy_variational_state

# +
# vs.reset()
# s = vs.samples
# s = s.reshape(-1, s.shape[-1])
# np.unique(s, return_counts=True, axis=0)

# +
# for beta in [1, 0.9, 0.8, 0.7]:
#     vs_sampler = copy_variational_state(vs, n_hot=4, apply_fun=lambda *args: vs._apply_fun(*args)*beta)
#     # for _ in range(5):
#     #     vs_sampler.reset()
#     #     vs_sampler.samples
#     print_mpi(vs_sampler.sampler_state.acceptance)    
#     s = vs_sampler.samples
#     s = s.reshape(-1, s.shape[-1])
#     d = (s[:,:hi.n_orbitals] + s[:,hi.n_orbitals:] == 2).sum(axis=-1)
#     d, c = np.unique(d, return_counts=True, axis=0)
#     # idxs = np.argsort(c)[::-1]
#     # s = s[idxs,:]
#     # c = c[idxs]
#     # lv = vs.log_value(s)
    
#     # plt.scatter(lv, c/np.sum(c), label=f"beta = {beta}, acc={vs_sampler.sampler_state.acceptance}")
#     plt.scatter(d, c/np.sum(c), label=f"beta = {beta}, acc={vs_sampler.sampler_state.acceptance:2f}")
#     # print_mpi("D", (d >= 1).sum() / vs_sampler.n_samples)
#     # for a, b in zip(c[:10], d):
#     #     print_mpi(a, b)
# plt.legend()
# plt.yscale('log')
# # plt.xlabel("counts")
# # plt.ylabel("log_value")
# plt.show()

# + editable=true slideshow={"slide_type": ""}
# to_bytes on a sharded MCState is a JAX collective (gathers distributed arrays).
# It must be called on ALL ranks — only the file write is gated on rank 0.
if do_vmc:
    _vs_bytes = flax.serialization.to_bytes(vs.variables)
    if is_root_node():
        # MUST ALWAYS DO THIS SO WE KNOW IT RAN ALREADY!!!
        fname = os.path.join(exp_folder, "v0.mpack")
        printr("Saving model to:", fname)
        with open(fname, 'wb') as file:
            file.write(_vs_bytes)

        fname = os.path.join(exp_folder, "v0.pkl")
        printr("Saving model to:", fname)
        with open(fname, 'wb') as file:
            # Pickle dictionary using protocol 0.
            pickle.dump(vs.variables, file)
        printr("Done saving model", flush=True)

    import orjson
    # def _convert_params_reim(p):
    #     p = np.ascontiguousarray(np.array(p))
    #     if np.iscomplexobj(p):
    #         p = {"_real":np.ascontiguousarray(p.real), "_imag":np.ascontiguousarray(p.imag)}
    #     return p
    # params = jax.tree.map(_convert_params_reim, vs.parameters)
    params = jax.tree.map(np.array, vs.parameters) # to numpy
    s = orjson.dumps(params, option=orjson.OPT_SERIALIZE_NUMPY)
    fname = os.path.join(exp_folder, "v0.json")
    if is_root_node():
        with open(fname, "wb") as file:
            file.write(s)
    printr("Done saving json of MF parameters", flush=True)
        
        
    # if not hi.is_indexable:
    #     warnings.warn("Requesting to save v0, but hilbert is not indexable, so skipping")
    # else:
    #     v0 = vs.to_array(normalize=False)
    #     if is_root_node():
    #         fname = os.path.join(exp_folder, "v0_array.mpack")
    #         print_mpi("Saving v0 array:", fname)
    #         jax.numpy.save(fname, v0)

# dump the VMC samples ground state reference
if do_vmc:
    dump_samples(-1, exp_folder)

# +
import json

if mymac and do_vmc:
    with open(f"{vmc_log_path}.log", 'r') as f:
        data = json.load(f)
    iters = data["Energy"]["iters"]
    if vmc_cfg.use_sc:
        energy = data["Energy"]["value"]    
    else:
        if "Mean" in data["Energy"]:
            energy = data["Energy"]["Mean"]["real"]    
        else:
            energy = data["Energy"]["value"]    
    printr("Minimum energy = ", np.min(energy))
    
    plt.plot(iters, energy - np.min(energy), lw=3, color='black')
    # plt.yscale('log')
    plt.title("SINGLE PARTICLE ENERGY (NOT TOTAL)")
    plt.show()

# + editable=true slideshow={"slide_type": ""}
# vs.parameters
# -

hi_indexable = hi.is_indexable and hi.n_states <= 1024
printr("hi_indexable? = ", hi_indexable, flush=True)

# +
# # going from dumb netket convention to mine
# # if args.restricted:
# #     x0 = gs.state.parameters["M"].T
# # else:
# #     if ma.generalized:
# #         x0 = gs.state.parameters["M"].T
# #     else:
# #         x0 = jnp.concatenate([gs.state.parameters[f"M_{i}"].T for i in range(hi.n_spin_subsectors)], axis=0)
# x0 = gs.state.parameters["M"].T
# assert x0.shape == (hi.n_fermions, hi.size)
# x0.shape
# -

printr("Transform variables to obtain x0", flush=True)
x0 = variable_transformation(vs.parameters, use_jnp=False)
# watch out: this is complex object (later we map to real + imag)
# x0.shape, x0.dtype

x0

if mymac and vmc_cfg.use_thf:
    from src.operator.meanfield_ft_direct import (
        check_particle_number_spinless,
        check_particle_number_spinful,
        compare_free_energy_spinless,
        full_verify_spinless,
    )

    printr("Beta0 = ", beta0)
    if hi.spin is None:
        check_particle_number_spinless(x0[1], hi.n_fermions)
        compare_free_energy_spinless(x0, hi, g, 1.0, V0, None, beta0)
        full_verify_spinless(hi, g, t=1.0, V=V0, beta=beta0)
    else:
        check_particle_number_spinful(x0[1], x0[3], *hi.n_fermions_per_spin)


hi

vs.parameters

printr("Estimate quantities with vs", flush=True)
printr("Energy we had before for the ground state = ", vs.expect(ham_0), flush=True)
printr("Should be the same computed with slater condon = ", mf_energy_fn(x0), flush=True)

kappa, Eshift = mf_kappa_fn(x0)
Eshift

kappa #real because hamiltonian

# see if it's highly accuraate


# +
# we have it available!
# from src import SlaterCondonDriver
# opt = nk.optimizer.Sgd(vmc_cfg.lr)
# gs_cs = SlaterCondonDriver(vs, mf_energy_fn, variable_transformation, optimizer=opt, use_hessian=False)
# gs_cs.run(100, out='test')

# +
# if mymac and do_vmc:
#     with open(f"test.log", 'r') as f:
#         data = json.load(f)
#     iters = data["Energy"]["iters"]
#     energy = data["Energy"]["value"]    
#     print_mpi("Minimum energy = ", np.min(energy))
    
#     plt.plot(iters, energy, lw=3, color='black')
#     plt.title("SINGLE PARTICLE ENERGY (NOT TOTAL)")
#     plt.show()
# -

vs.parameters

mf_ham = MFFermionHamiltonian2ndJax(hi, kappa, constant=Eshift)
mf_ham

# +
# mf_ham.sparsity

# +
# check: the mf_ham with ground state mean field must be same for ground state as on the original hamiltonian
# vs.expect(mf_ham), vs.expect(ham_0.hamiltonian)

# +
# vs.expect(mf_ham).mean - vs.expect(ham_0.hamiltonian).mean
# -

printr("Should also be the same if we just plug in the Mean field hamiltonian on the original slater ground state", flush=True)
E0_slater_ref = vs.expect(mf_ham)
E0_slater_ref

E1 = vs.expect(mf_ham).mean
E2 = vs.expect(ham_0).mean
if not np.isclose(E1, E2):
    printr(E1, flush=True)
    printr(E2, flush=True)
    warnings.warn("mf_ham seems wrong (using a mf ham or using a MF slater determinant should give the same result)")

if mymac and hi_indexable:
    printr("Running ED")
    E1 = nk.exact.lanczos_ed(mf_ham, k=1)
    E2 = vs.expect(ham_0).mean
    if not np.isclose(E1, E2):
        printr(E1, flush=True)
        printr(E2, flush=True)
        printr("difference = ", E1-E2, flush=True)
        warnings.warn("Mean field ground state and ground state of hamiltonian with mean field state are not the same")

# +
# the ground state should be the ground state of the mf hamiltonian using that ground state as the mean field
#nk.exact.lanczos_ed(mf_ham, k=8)

# +
#nk.exact.lanczos_ed(mf_ham, k=1) - vs.expect(mf_ham).mean
# -

if mymac and hi_indexable:
    E1 = nk.exact.lanczos_ed(mf_ham, k=1)
    E2 = vs.expect(mf_ham).mean
    if not np.isclose(E1, E2):
        printr("Exact MF GS = ", E1)
        printr("VMC MF GS = ", E2)
        warnings.warn("Exact MF ham ground state and VMC ground state of mf ham are not the same")

# get the mean-field orbitals and spectrum
# NOTE: THIS IS SINGLE PARTICLE, so many-body is sum of the lowest!
Es_mf = mf_ham.meanfield_spectrum()
Es_mf

_Etmp = mf_ham._constant
mf_spectrum = mf_ham.meanfield_spectrum()
for i, nf in enumerate(hi.n_fermions_per_spin):
    _Etmp += mf_spectrum[i,:nf].sum()
printr("Single particle mf ground state:", _Etmp, flush=True)

hi

E0_mf = mf_ham.meanfield_gs()
printr("Single particle mf ground state (direct):", E0_mf, flush=True)
E0_mf

# +
from src.operator.observables import (
    site_occupations, density_correlations, 
    spin_correlations, hopping_correlations,
    average_density_correlations, average_site_occupation,
    Sz_correlations, average_Sz_correlation,
)
from src.operator import DiagonalOperator

# DIAGONAL OPERATORS!!!
obs = {}

obs = {
    **obs,
    **site_occupations(hi, g, sz='ud'),
    # **density_correlations(hi, g, sz='ud'),
    # **average_density_correlations(hi, g),
    # **average_site_occupation(hi, g),
}

# print("OBS = ", obs, flush=True)

if not spinless:
    # sz = spin
    obs = {
        **obs, 
        # **spin_correlations(hi, g), 
        # **Sz_correlations(hi, g), 
        # **average_Sz_correlation(hi, g)
    }

# wrap them to make faster

for k, o in obs.items():
    assert o.max_conn_size == 1
    obs[k] = DiagonalOperator(operator=o)

# NON DIAGONAL OPERATORS !!!

obs = {
    **obs,
    "ham_t" : ham_t,
}
if mymac:
    obs = {
        **obs,
        "ham_0" : ham_0,
        "mf_ham0" : mf_ham,
    }

if cfg.calc_hoppings:
    # move some expensive stuff here
    obs = {**obs, **hopping_correlations(hi, g, sz='ud'),}
    obs = {
        **obs,
        "ham_0" : ham_0,
        # "ham_t" : ham_t,
        "mf_ham0" : mf_ham,
    }

for k, o in obs.items():
    if hasattr(o, "_setup"):
        o._setup()
    mcs = o.max_conn_size
    if not isinstance(o, DiagonalOperator):
        printr(f"{k} has n_conn={mcs}", flush=True)
        printr(f"{k} has n_conn_samples={mcs*model_cfg.n_samples}", flush=True)
    # print_mpi("="*10)
    # print_mpi("key = ", k)
    # print_mpi("-"*10)
    # print_mpi(o.operator_string())
# -

# # Create the finite temperature orbitals

vs.parameters

Es_mf, orbs_mf = mf_ham.meanfield_spectrum(return_eigenvectors=True)
Es_mf.shape

if mymac:
    for s in range(Es_mf.shape[0]):
        for e in Es_mf[s]:
            printr("s, e", s, e)
            plt.plot([s, s+1],[e, e], color=['red', 'blue'][s])
    plt.show()

if mymac:
    for orbs_mf_s in orbs_mf:
        for orb in orbs_mf_s:
            plt.plot(np.arange(orb.size), np.abs(orb)**2)
    plt.show()

if mymac:
    for i in range(orbs_mf.shape[1]):
        fig, axes = plt.subplots(ncols=orbs_mf.shape[0], figsize=(10, 2))
        if not hasattr(axes, "__len__"):
            axes = [axes]
        for s in range(orbs_mf.shape[0]):
            orb = orbs_mf[s, i]
            axes[s].plot(np.arange(orb.size), np.abs(orb), color='grey')
            axes[s].plot(np.arange(orb.size), orb.real, color='blue')
            axes[s].plot(np.arange(orb.size), orb.imag, color='red')
        plt.show()

if mymac:
    S = jnp.einsum('sai,sbi->sab', orbs_mf.conj(), orbs_mf)
    plt.matshow(S[0])

# +
# assert not args.restricted

from src.models.finiteT.thermal import make_thermal_orbitals

def make_thermal_orbs_at_beta(beta):
    make_thermal = partial(make_thermal_orbitals, rotate_aux=False)
    th_orbs = jax.vmap(make_thermal, in_axes=(0, 0, None))(orbs_mf, Es_mf, beta)
    th_orbs = jax.scipy.linalg.block_diag(*list(th_orbs))
    return th_orbs
    

if do_work_op:
    printr("preparing initial state at beta = ", beta0)
    for orbs_mf_s in orbs_mf:
        assert np.allclose(orbs_mf_s.conj() @ orbs_mf_s.T, np.eye(orbs_mf_s.shape[0])), "should be normalized and orthogonal, check this"
    
    make_thermal = partial(make_thermal_orbitals, rotate_aux=False)
    th_orbs = jax.vmap(make_thermal, in_axes=(0, 0, None))(orbs_mf, Es_mf, beta0)
    printr("th_orbs_shape = ", th_orbs.shape)
    # show the pair orbital
    if mymac:
        printr("Phi")
        fig, axes = plt.subplots(ncols=th_orbs.shape[0], figsize=(10, 4))
        if not hasattr(axes, "__len__"):
            axes = [axes]
        for i in range(th_orbs.shape[0]):
            im = axes[i].matshow(th_orbs[i])
            plt.colorbar(im, ax=axes[i])
        plt.show()
        # abs
        printr("Phi**2")
        fig, axes = plt.subplots(ncols=th_orbs.shape[0], figsize=(10, 4))
        if not hasattr(axes, "__len__"):
            axes = [axes]
        for i in range(th_orbs.shape[0]):
            im = axes[i].matshow(np.abs(th_orbs[i])**2)
            plt.colorbar(im, ax=axes[i])
        plt.show()
    printr(th_orbs.shape)
else:
    th_orbs = jnp.stack([jnp.eye(hi.n_orbitals, dtype=float)]*hi.n_spin_subsectors, axis=0)
    printr(th_orbs.shape)

if mymac:
    # equal spin
    printr("Looking at decay of phi as function of the distance")
    plt.plot([0, g.extent[0]//2], [th_orbs[0,0,0], th_orbs[0,0,np.argmax(g.distances()[0,:])]])
    plt.scatter(g.distances().ravel(), th_orbs[0].ravel(), color='red')
    plt.scatter(g.distances().ravel(), th_orbs[1].ravel(), color='blue')
    plt.yscale('log')
    plt.show()

# +
# check some things:

# symmetric in the physical and unphysical part
is_ph_symm = np.allclose(np.swapaxes(th_orbs, -2, -1), th_orbs)
printr("P-A symmetric orbs:", is_ph_symm, flush=True)
is_spin_symm = np.allclose(th_orbs[::-1, ...], th_orbs)
printr("spin symmetric orbs:", is_spin_symm)
# -

th_orbs[0]

th_orbs[1]

hi

# +
# -

if mymac and hi_indexable:
    E_mf_beta = mf_ham.meanfield_thermal_energy(beta0, enumerate=True)
    printr("E_mf_beta = ", E_mf_beta)


# +
# if mymac and not use_mpi:
#     for s in range(Es_mf.shape[0]):
#         for e in Es_mf[s]:
#             print_mpi("s, e", s, e)
#             plt.plot([s, s+1],[e, e], color=['green', 'blue'][s])
#     plt.axhline(mf_ham.meanfield_thermal_energy(args.beta).real-mf_ham._constant, color='red', linestyle='--')
#     plt.show()

# +
def string_pair_orbitals(th_orbs, one_row=True):
    s = "="*100 + "\n"
    s += " THERMAL ORBITALS "  + "\n"
    s += "="*100  + "\n"
    for ths in th_orbs:
        for row in ths:
            row = [f"{e:.2f}" for e in row]
            s += " ".join(row) + "\n"
            if one_row:
                break
        s += "--- diagonal = \n"
        row = [f"{e:.2f}" for e in np.diag(ths)]
        s += " ".join(row) + "\n"
        s += "-------"
    return s

printr(string_pair_orbitals(th_orbs, one_row=False), flush=True)
# -

# # Finite temperature state

# +
import flax.linen as nn
# from src.callback import (
#     nans_callback, variance_target_callback, 
#     gradient_norm_callback, grad_norms_callback, r2_callback,
#     adapt_sweep_size_callback
# )
from src.models import PositionEncoding, DistanceEncoding

# from src.sampler import MetropolisParticleExchangeDoubled
from src.models.utils import matrix_to_init
from src.models.finiteT.thermal import identity_thermal_init, noisy_identity_thermal_init
from src.operator import ThermofieldDoubledOperatorJax
from src.operator.thermofield_operator import work_operator_dense
from jax.nn.initializers import normal

# from src.optimizer import smooth_svd
# from src.tdvp import TDVP
from fidelity.src.exact_dynamics import ExactDynamics
# from src.driver import fQDynamics
# from src.operator import TevoGenerator
from jax.scipy.sparse.linalg import cg
# from src.optimizer import block_solver
import netket.nn as nknn

from src.models.finiteT import TFDState, TFDStateLastOptimizedV3

# %load_ext autoreload
# %autoreload 2
# -

minimal = True # always
holomorphic = False

hid = nk.hilbert.DoubledHilbert(hi)
hid

# print_mpi("pair_orbitals = ", pair_orbitals, flush=True)
th_orbs_mat = jax.scipy.linalg.block_diag(*list(th_orbs))
assert th_orbs_mat.shape == (hi.size, hi.size)
assert not jnp.iscomplexobj(th_orbs_mat), "why would this happen?"
pair_matrix_init = matrix_to_init(th_orbs_mat)
pair_matrix_init_noise = matrix_to_init(th_orbs_mat, std=1e-2)

pair_matrix_init

mf_ham_phys = ThermofieldDoubledOperatorJax(op=mf_ham)
mf_ham_phys

# +
# the default is if we're NOT compressing, so initializing to the MF model

model_name = str(model_cfg.name)
printr("Model name = ", model_name)

if cfg.single_precision:
    param_dtype = jnp.float32
else:
    param_dtype = jnp.float64
printr("param_dtype = ", param_dtype, flush=True)
def make_thermal_model(
        use_bf=model_cfg.use_bf, 
        use_j=model_cfg.use_j, 
        pair_matrix_init=pair_matrix_init,
        # prefac_init=jax.nn.initializers.constant(-1),
        prefac_init=jax.nn.initializers.zeros,
        model_name=str(model_cfg.name)
    ):
    printr("Creating model with model_name = ", model_name)
    if model_name == 'basic':
        printr("Using model TFDState", flush=True)
        ma = TFDState(
            hi, g,
            n_layers=model_cfg.n_layers,
            hidden_dim=model_cfg.n_hidden_dim,
            pair_matrix_init=pair_matrix_init,
            use_bf=use_bf,
            use_j=use_j,
            small_det=model_cfg.small_det,
            prefac_init=prefac_init, # reminder: I take the relu
            param_dtype=param_dtype
        )
    elif model_name == 'lastv3':
        if not model_cfg.optimized:
            raise ValueError('lastv3 requires model.optimized=True')
        ma_fn = partial(TFDStateLastOptimizedV3, use_qk=model_cfg.use_qk, new_jast=model_cfg.new_jast, use_edge_int=model_cfg.use_edge_int)
        ma = ma_fn(
            hi, g,
            n_layers=model_cfg.n_layers,
            hidden_dim=model_cfg.n_hidden_dim,
            n_heads=model_cfg.n_heads,
            output_dim_orbs=model_cfg.n_per_orb,
            use_vit=model_cfg.use_vit,
            use_bf=use_bf,
            use_j=use_j,
            n_det=model_cfg.n_det,
            n_layers_orbs=model_cfg.n_layers_orbs,
            small_det=model_cfg.small_det,
            pair_matrix_init=pair_matrix_init,
            prefac_init=prefac_init,
            param_dtype=param_dtype,
            include_pos=(not model_cfg.transl_inv)
        )
    else:
        raise ValueError(f"Unknown internal model {model_name!r}")
    return ma

ma_kwargs = {}
if th_cfg.compress:
    # in this case we have much more freedom!!!
    printr("Compressing, so model deviates from the mean field", flush=True)
    ma_kwargs["pair_matrix_init"] = pair_matrix_init_noise
    ma_kwargs["prefac_init"] = jax.nn.initializers.constant(1) # just ok number
    
if th_cfg.sep_init:
    printr("Using separate initial state...")
    ma0 = make_thermal_model(use_j=False, use_bf=False, pair_matrix_init=pair_matrix_init, model_name='basic')
    printr("model_name = ", model_name)
    # also set properties of the vs model
    ma_kwargs["pair_matrix_init"] = pair_matrix_init_noise
    # ma_kwargs["prefac_init"] = None
    # ma_kwargs["prefac_init"] = jax.nn.initializers.constant(1e-2) # optimize mean field first
    # ma_kwargs["prefac_init"] = jax.nn.initializers.constant(1) # just ok number
    ma_kwargs["prefac_init"] = jax.nn.initializers.zeros
    

# if th_cfg.imp_sampling:
#     imp_sampling_beta = th_cfg.imp_sampling_beta
#     printr("making importance sampling model")
#     _tmp = make_thermal_orbs_at_beta(imp_sampling_beta) # let's take that one
#     _tmp = matrix_to_init(_tmp)
#     ma_is = make_thermal_model(use_j=False, use_bf=False, pair_matrix_init=_tmp, model_name='basic')

    

ma = make_thermal_model(**ma_kwargs)
ma

# +
# sa = nk.sampler.MetropolisFermionHop(hi, graph=g, spin_symmetric=True)
# sa

# +
printr("="*100, flush=True)
printr("holomorphic:", holomorphic)
printr("model = ", ma, flush=True)

from src.sampler import (
    DiagonalExchangeRule,
    FermionSiteExchangeRule,
    DoubleFermionRule,
    PASwapRule,
    DiagonalExchangeAnchoredRule,
)

if spinless:
    sampler_graph = g
else:
    # for the spin
    sampler_graph = nk.graph.disjoint_union(g, g)
doubled_graph = nk.graph.DoubledGraph(sampler_graph)

if model_cfg.use_site_exch:
    # for reproducibility
    
    if model_cfg.use_site_exch:
        rule = FermionSiteExchangeRule(hid.physical, graph=g, d_max=1)
    else:
        rule = nk.sampler.rules.FermionHopRule(hid.physical, graph=g, spin_symmetric=True) # doubles it for us

    
    rule = DoubleFermionRule(rule) # just double it
    
    if th_cfg.diag_prob is not None:
        printr("Nonzero diag_prob = ", th_cfg.diag_prob, flush=True)
        rules = (
            rule, # must get full independent graph
            DiagonalExchangeRule(hid, physical_graph=sampler_graph), # needs doubled hilbert, but physical graph
            # DiagonalExchangeAnchoredRule(hid, physical_graph=sampler_graph, d_max=1, anchor_phys=True),
            # DiagonalExchangeAnchoredRule(hid, physical_graph=sampler_graph, d_max=1, anchor_phys=False),
            PASwapRule(),
        )
        probabilities = doubled_exchange_probabilities(th_cfg.diag_prob, th_cfg.pa_swap_prob)
        # probabilities = (1-th_cfg.diag_prob-swap_prob, th_cfg.diag_prob/2, th_cfg.diag_prob/2, swap_prob)
        
        rule = nk.sampler.rules.MultipleRules(rules, probabilities)
        
    sa = nk.sampler.MetropolisSampler(hid, rule, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hid.size*model_cfg.sweep_fac)))
else:
    
    if th_cfg.diag_prob is None:
        # FermionHop doesn't work for doubled space...
        # sa = nk.sampler.MetropolisFermionHop(hid, graph=doubled_graph, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hid.size*model_cfg.sweep_fac)))
        sa = nk.sampler.MetropolisExchange(hid, graph=doubled_graph, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hid.size*model_cfg.sweep_fac)))
    else:
        printr("Nonzero diag_prob = ", th_cfg.diag_prob, flush=True)
        rules = (
            nk.sampler.rules.ExchangeRule(graph=doubled_graph), # must get full independent graph
            DiagonalExchangeRule(hid, physical_graph=sampler_graph), # needs doubled hilbert, but physical graph
            # DiagonalExchangeAnchoredRule(hid, physical_graph=sampler_graph, d_max=1, anchor_phys=True),
            # DiagonalExchangeAnchoredRule(hid, physical_graph=sampler_graph, d_max=1, anchor_phys=False),
            PASwapRule(),
        )
        probabilities = doubled_exchange_probabilities(th_cfg.diag_prob, th_cfg.pa_swap_prob)
        # probabilities = (1-th_cfg.diag_prob-swap_prob, th_cfg.diag_prob/2, th_cfg.diag_prob/2, swap_prob)
        
        rule = nk.sampler.rules.MultipleRules(rules, probabilities)
        
        sa = nk.sampler.MetropolisSampler(hid, rule, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hid.size*model_cfg.sweep_fac)))
if cfg.exact_mc:
    # just overwrite
    sa = nk.sampler.ExactSampler(hid)

printr("Sampler = ", sa)

# +
# ma = nk.models.LogStateVector(hi)
vs0 = None
if th_cfg.sep_init:
    assert th_cfg.implicit, "only works with implicit"
    if cfg.fullsum:
        vs0 = nk.vqs.FullSumState(hid, ma0, **state_seed_kwargs(cfg.seed, "thermal-initial", sampled=False))
    else:
        vs0 = nk.vqs.MCState(sa, ma0, n_discard_per_chain=model_cfg.n_discard, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size, **state_seed_kwargs(cfg.seed, "thermal-initial", sampled=True))
    vs0 = initialize_diagonal_samples(vs0)
        # vs = nk.vqs.MCMixedState(sa, ma, n_discard_per_chain=args.n_discard_per_chain, n_samples=args.n_samples, chunk_size=args.chunk_size)
        # if vs.chunk_size is None:.
        #     vs.chunk_size = vs.n_samples // nkjax.device_count()()
    if hasattr(vs0, "samples"):
        printr("RUNNING v0 THERMAL STATE HOT!", flush=True)
        for _ in range(10):
            vs0.samples
            vs0.reset()
        if hasattr(vs0.sampler_state, "acceptance"):
            printr("Acceptance v0 = ", vs0.sampler_state.acceptance, flush=True)
        
vs_is = None
if th_cfg.imp_sampling and not cfg.fullsum:
    assert th_cfg.implicit, "only works with implicit"
    sa_is = sa.replace(machine_pow=th_cfg.imp_sampling_pow) # let's just take another factor
    vs_is = nk.vqs.MCState(sa_is, ma, n_discard_per_chain=model_cfg.n_discard, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size, **state_seed_kwargs(cfg.seed, "importance", sampled=True))
    vs_is = initialize_diagonal_samples(vs_is)
    # vs = nk.vqs.MCMixedState(sa, ma, n_discard_per_chain=args.n_discard_per_chain, n_samples=args.n_samples, chunk_size=args.chunk_size)
    # if vs.chunk_size is None:.
    #     vs.chunk_size = vs.n_samples // nkjax.device_count()()
    if hasattr(vs_is, "samples"):
        printr("RUNNING vs_is THERMAL STATE HOT!", flush=True)
        for _ in range(10):
            vs_is.samples
            vs_is.reset()
        if hasattr(vs_is.sampler_state, "acceptance"):
            printr("Acceptance = ", vs_is.sampler_state.acceptance, flush=True)
    

if cfg.fullsum:
    vs = nk.vqs.FullSumState(hid, ma, **state_seed_kwargs(cfg.seed, "thermal-main", sampled=False))
else:
    vs = nk.vqs.MCState(sa, ma, n_discard_per_chain=model_cfg.n_discard, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size, **state_seed_kwargs(cfg.seed, "thermal-main", sampled=True))
    # vs = nk.vqs.MCMixedState(sa, ma, n_discard_per_chain=args.n_discard_per_chain, n_samples=args.n_samples, chunk_size=args.chunk_size)
    # if vs.chunk_size is None:.
    #     vs.chunk_size = vs.n_samples // nkjax.device_count()()
printr("vs = ", vs, flush=True)

# burn in a bit to get this state right (it's in doubled space and has structure)
if hasattr(vs, "samples"):
    printr("RUNNING THERMAL STATE HOT!", flush=True)
    for _ in range(10):
        vs.samples
        vs.reset()
    if hasattr(vs.sampler_state, "acceptance"):
        printr("Acceptance = ", vs.sampler_state.acceptance, flush=True)
# -

hi

if th_cfg.load_comp is not None:
    if not os.path.exists(th_cfg.load_comp):
        printr("COMP not found in load_comp = ", th_cfg.load_comp, flush=True)
        raise ValueError("Couldn't find load_comp file")
    else:
        # fname_v0 = os.path.join(exp_folder, "v0.mpack")
        fname_v0 = th_cfg.load_comp
        printr("Loading COMP model from:", fname_v0)
        with open(fname_v0, 'rb') as file:
            vs.variables = flax.serialization.from_bytes(vs.variables, file.read())
            
        # let's be sure they are on the gpus
        @jax.jit
        def _jnp_jit(v):
            return jax.tree.map(jnp.array, v)
        vs.variables = _jnp_jit(vs.variables)
            
        if hasattr(vs, "samples"):
            printr("running hot after loading thermal state", flush=True)
            for _ in range(4): # run hot
                vs.samples
                vs.reset()
                
        printr("Estimate E_T (loaded thermal)", vs.expect(mf_ham_phys))
elif th_cfg.compress:
    from fidelity.src.optimizer import smooth_svd
    from fidelity.src.driver import InfidelityOptimizer
    printr("COMPRESSION!")
    ma_mf_th = make_thermal_model(use_j=False, use_bf=False, pair_matrix_init=pair_matrix_init)
    printr("Thermal mf model = ", ma_mf_th)
    if cfg.fullsum:
        vs_mf_th = nk.vqs.FullSumState(hid, ma_mf_th, **state_seed_kwargs(cfg.seed, "thermal-compression", sampled=False))
    else:
        vs_mf_th = nk.vqs.MCState(sa, ma_mf_th, n_discard_per_chain=model_cfg.n_discard, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size, **state_seed_kwargs(cfg.seed, "thermal-compression", sampled=True))
    printr("vs_mf_th parameters: \n", jax.tree.map(lambda x: x.shape, vs_mf_th.parameters), flush=True)
    if hasattr(vs_mf_th, "samples"):
        printr("Run mf hot")
        for _ in range(5):
            vs_mf_th.samples
            vs_mf_th.reset()
        if hasattr(vs_mf_th.sampler_state, "acceptance"):
            printr("Acceptance vs_mf_th = ", vs_mf_th.sampler_state.acceptance, flush=True)


    printr("Estimate E_0MF(beta) (created mf)", vs_mf_th.expect(mf_ham_phys), flush=True)
    
    import optax
    n_iters = th_cfg.n_iters_comp
    if n_iters is None:
        n_iters = th_cfg.n_iters*10
    div_factor = 1000
    lr_schedule = optax.schedules.cosine_onecycle_schedule(n_iters, th_cfg.lr, pct_start=0.3, div_factor = div_factor, final_div_factor=10/div_factor)

    optimizer = nk.optimizer.Sgd(lr_schedule)
    diag_shift = th_cfg.diag_shift
    preconditioner = None
    min_sr = None

    if vs.n_parameters <= 10 or not hasattr(vs, "samples"): # or True:
        solver = cg
        qgt = nk.optimizer.qgt.QGTJacobianDense
        diag_scale = 1e-10
        if th_cfg.block_sr:
            solver = block_solver(solver, vs.parameters)
        preconditioner = nk.optimizer.SR(qgt, diag_shift=diag_shift, diag_scale=diag_scale, holomorphic=holomorphic, solver=solver)
        printr("Compressing with SR", preconditioner, flush=True)   
    else:
        # solver = partial(smooth_svd, acond=diag_shift, rcond=1e-10)
        # diag_shift = 0
        solver = cholesky
        min_sr = minSR(vs, solver=solver, diag_shift=diag_shift, use_ntk=True, chunk_size=model_cfg.chunk_size_bwd, method=str(th_cfg.minsr_method))
        printr("Compressing with minSR",min_sr,  flush=True)   
        
    printr("opt = ", optimizer)
    printr("sr = ", preconditioner)
    printr("min_sr = ", min_sr, flush=True)

    comp_log_path = os.path.join(exp_folder, "comp")

    printr("Create fidelity optimizer and optimize", flush=True)
    fid_opt = InfidelityOptimizer(
        vs_mf_th,
        opt,
        variational_state=vs,
        preconditioner=preconditioner,
        min_sr_conditioner=min_sr,
        is_unitary=True,
        n_sigma_check=3,
        n_redo=5,
        reestimate_bt=True,
        real_part=True,
        # imp_y_psi=True, # don't to it here
    )

    # print_mpi(vs.expect_and_grad(mf_ham_phys)[1])
    from fidelity.src.utils import TrackBestModel
    tracker = TrackBestModel(upper_value=False, absolute_value=True)
    # Configure explicit log flushing for distributed execution.
    _comp_log = nk.logging.JsonLog(comp_log_path, "w", save_params_every=50, write_every=50, autoflush_cost=0)
    fid_opt.run(
        n_iter=n_iters,
        out=_comp_log,
        callback=tracker,
    )
    best_step, best_loss, best_variables = tracker.get_best_step()
    printr("Best step = ", best_step, "with infidelity = ", best_loss, flush=True)
    vs.parameters = fid_opt.state.parameters
    printr("Estimate E_0MF(beta) (mf)", vs_mf_th.expect(mf_ham_phys), flush=True)
    printr("Estimate E_0MF(beta) (vs)", vs.expect(mf_ham_phys), flush=True)
    if mymac and hi_indexable:
        printr("MUST BE THE SAME AS:", E_mf_beta)
    
    # to_bytes on a sharded MCState is a JAX collective — must be called on ALL ranks.
    _vs_comp_bytes = flax.serialization.to_bytes(vs.variables)
    if is_root_node():
        # MUST ALWAYS DO THIS SO WE KNOW IT RAN ALREADY!!!
        fname = os.path.join(exp_folder, "v0_comp.mpack")
        printr("Saving comp model to:", fname)
        with open(fname, 'wb') as file:
            file.write(_vs_comp_bytes)

        fname = os.path.join(exp_folder, "v0_comp.pkl")
        printr("Saving comp model to:", fname)
        with open(fname, 'wb') as file:
            # Pickle dictionary using protocol 0.
            pickle.dump(vs.variables, file)
        printr("Done saving comp model", flush=True)
    
        # import orjson
        # params = jax.tree.map(np.array, vs.parameters) # to numpy
        # s = orjson.dumps(params, option=orjson.OPT_SERIALIZE_NUMPY)
        # fname = os.path.join(exp_folder, "v0_comp.json")
        # with open(fname, "wb") as file:
        #     file.write(s)
        # print_mpi("Done saving json of COMPRESSED parameters", flush=True)


if hasattr(vs, "samples") and hasattr(vs.sampler_state, "acceptance"):
    printr("ACCEPTANCE = ", vs.sampler_state.acceptance, flush=True)

# +
# vs.log_value(vs.samples)
# -

hi

hi.size

hi, g

# + editable=true slideshow={"slide_type": ""}


hi

vs.hilbert.size

# +
# # jax.config.update("jax_debug_nans", False)
# vs.expect_and_grad(work_op)
# -

hid

th_orbs.shape

printr("MODEL STATE = ", vs.model_state, flush=True)

x = vs.samples if hasattr(vs, "samples") else vs._all_states
printr("HOLO?", nk.utils.is_probably_holomorphic(vs._apply_fun, vs.parameters, x, model_state=vs.model_state), flush=True)

hi

# +
# jax.config.update('jax_disable_jit', True)

# +
# nk.exact.lanczos_ed(mf_ham_phys)
# -

# should give the same observable (e.g. the thermal energy) as before
# the state is now a thermal state (!!!)
printr(f"Compute mf energy with mean field hamiltonian in the doubled space (n_conn = {mf_ham_phys.max_conn_size})", flush=True)
# Eprint_mpi(f"Compute mf thermal energy with new parametes (n_conn = {mf_ham_phys.max_conn_size})", flush=True)
if th_cfg.compress and th_cfg.load_comp is None:
    printr("First with mean field state before compression")
    E_T = vs_mf_th.expect(mf_ham_phys)
    printr("E_T (MF) = ", E_T, flush=True)
    if hasattr(vs, "samples") and hasattr(vs.sampler_state, "acceptance"):
        printr("Acceptance = ", vs.sampler_state.acceptance, flush=True)
    printr("Next is on the approx compressed form", flush=True)
E_T = vs.expect(mf_ham_phys)
printr("E_T = ", E_T, flush=True)
if hasattr(vs, "samples") and hasattr(vs.sampler_state, "acceptance"):
    printr("Acceptance = ", vs.sampler_state.acceptance, flush=True)


E_T.mean

# +
# vs.variables
# -

if mymac and hi_indexable:
    printr("The true mean field thermal energy at beta =", beta0)
    E_mf_beta = mf_ham.meanfield_thermal_energy(beta0, enumerate=True)
    printr(E_mf_beta)

if mymac and hi_indexable:
    printr("Exact GS of the mean field hamiltonian in the doubled space")
    printr(nk.exact.lanczos_ed(mf_ham, k=1))

if mymac and hi_indexable:
    printr("Exact GS of the mean field hamiltonian")
    printr(nk.exact.lanczos_ed(mf_ham_phys, k=1))

vs.model_state

# +
# mu = mf_ham.chemical_potential(args.beta)
# mu

# +
# E_mf_beta
# -

mf_ham_phys.hilbert

vs.hilbert

# +
# vs.parameters
# -



# + editable=true slideshow={"slide_type": ""}
# E_T.mean, E_mf_beta

# +
# E1 = E_T.mean
# E2 = E_mf_beta
# if not np.isclose(E1, E2):
#     print_mpi(E1)
#     print_mpi(E2)
#     s = "NOT THE SAME THERMAL ENERGY" + str(E_T.mean) + " vs "+ str(E_mf_beta)+ " (while they both estimate the mean-field (!) thermal energy of the previous part in the enlarged space"
#     warnings.warn(s)
# -

# # Finite T of another Hamiltonian (imaginary tevo)

from src.utils import insert_and_broadcast_axis

init_ham = mf_ham if do_work_op else None
init_ham

kappa.shape

Es_mf

coeff = beta0 / beta
printr("Coefficient beta0/beta:", coeff, flush=True)
work_op = ThermofieldDoubledOperatorJax(op=ham_t, op_tf=init_ham, coeff_tf=coeff)
work_op._setup()
work_op

printr("Ratio betas:", work_op._coeff_tf, flush=True)

work_op.is_hermitian

obs_doubled = {}
for k, o in obs.items():
    o_doubled = ThermofieldDoubledOperatorJax(o, dtype=o.dtype)
    if isinstance(o, DiagonalOperator):
        o_doubled = DiagonalOperator(operator=o_doubled) # make diagonal
    obs_doubled[k] = o_doubled
obs_doubled

# +
# from src.utils import pytree_array_string

# print_mpi(pytree_array_string(vs.parameters), flush=True)
# -

printr("n_parameters = ", vs.n_parameters, flush=True)


# +
# vs.log_value(vs.hilbert.all_states())

# +
# vs_1.to_array(normalize=False)

# +
# vs.to_array(normalize=False)
# -

def _norm_per_block(tree):
    def _per_node(x):
        n = jnp.linalg.norm(x)
        s = f"{x.shape} -> " + str(n)
        if np.isnan(n):
            s += " "*20
            s += " ***********************"
        if np.isclose(n, 0):
            s += " "*20
            s += " 00000000000000000000000"
        return s
    printr(json.dumps(jax.tree.map(_per_node, tree), indent=4))
# _norm_per_block(vs_1.parameters)
# print_mpi("parameters")
# _norm_per_block(vs.parameters)
# print_mpi("="*100)


work_op.physical_operator._V, work_op.thermofield_operator

printr("Work operator max_conn = ", work_op.max_conn_size, flush=True)

def add_truncnorm_noise_pytree(
    key,
    tree,
    *,
    scale: float = 1e-2,           # e.g., 2.0 for He, 1.0 for Glorot
    mode: str = "fan_in",         # "fan_in", "fan_out", or "fan_avg"
    clip_at: float = None,
):
    """
    Add variance-scaled truncated-normal noise to each float array leaf.
    Uses jax.nn.initializers.variance_scaling(..., distribution="truncated_normal").
    Returns (noisy_tree, next_key).
    """
    printr("Adding noise to the whole tree", scale, clip_at)
    init = jax.nn.initializers.variance_scaling(
        scale=scale, mode=mode, distribution="truncated_normal"
    )

    leaves, treedef = jax.tree_util.tree_flatten(tree)
    subkeys = jax.random.split(key, len(leaves))
    new_leaves = []
    for k, leaf in zip(subkeys, leaves):
        if leaf.ndim >= 2:
            leaf_noise = init(k, leaf.shape, leaf.dtype)
        else:
            leaf_noise = scale*jax.random.normal(key, shape=leaf.shape, dtype=leaf.dtype)
        leaf_noise = leaf_noise.astype(leaf.dtype)
        new_leaf = leaf + leaf_noise
        if clip_at is not None:
            new_leaf = jnp.clip(new_leaf, min=-clip_at, max=clip_at)
        new_leaves.append(new_leaf)
    return jax.tree_util.tree_unflatten(treedef, new_leaves)

def add_random_noise_prefac(key, parameters, prefac_nmf=1.0):
    if "prefac_nmf" in parameters:
        printr("CHANGING: prefac_nmf = ", prefac_nmf)
        c = flax.core.copy(parameters)
        cval = c["prefac_nmf"]
        c["prefac_nmf"] = jnp.full(cval.shape, prefac_nmf, dtype=cval.dtype)
    else:
        c = parameters
    assert jax.tree.structure(c) == jax.tree.structure(parameters)
    return c

def random_noise_callback(key, parameters, driver, prefac_nmf=1.0, first_step=True):
    proj_counter, step_count, t = driver._proj_counter, driver._step_count, driver.t
    parameters = copy.deepcopy(parameters)
    parameters = add_truncnorm_noise_pytree(key, parameters, scale=1e-4)#, clip_at=10)
    # parameters = add_truncnorm_noise_pytree(key, parameters, scale=1e-3, clip_at=10)
    if not first_step or (np.isclose(t, 0) and proj_counter == 0):
        return add_random_noise_prefac(key, parameters, prefac_nmf=prefac_nmf)
    elif "prefac_nmf" in parameters and np.abs(parameters["prefac_nmf"]) < 1e-2:
        return add_random_noise_prefac(key, parameters, prefac_nmf=1e-1)
    else:
        if "prefac_nmf" in parameters:
            printr("Current prefac_nmf = ", parameters["prefac_nmf"])
        return parameters


# vs.log_value(vs.samples)

# temporarily change it
if not cfg.fullsum:
    vs.chunk_size = model_cfg.chunk_size_bwd
printr("Variables")
orig_params = flax.core.copy(vs.parameters)
_norm_per_block(vs.variables)
printr("="*100)
printr("gradients before anything")
_norm_per_block(vs.expect_and_grad(work_op)[1])
params = add_random_noise_prefac(tmp, vs.parameters, prefac_nmf=th_cfg.prefac_nmf)
printr("-"*100)
printr("Variables after treating")
_norm_per_block(params)
printr("="*100)
printr("gradients after treating")
vs.parameters = params
_E, _Eg = vs.expect_and_grad(work_op)
_norm_per_block(_Eg)
printr("With energy = ", _E, flush=True)

# ------------- sample inspection
# take 10 samples from each chain
if hasattr(vs, "samples"):
    s = vs.samples[:16,0,:].reshape(-1, vs.hilbert.size)
    lvs = vs.log_value(s)
    printr("Samples to expect = ")
    for si, lvsi in zip(s, lvs):
        printr(si, "->", lvsi)

if hasattr(vs, "samples"):
    s = vs.samples.reshape(-1, vs.hilbert.size)
    lvs = vs.log_value(s)
    idx_max = np.argmax(lvs.real)
    s = s[idx_max]
    printr("Sample to expect = ")
    s = s.reshape(2, vs.hilbert.physical.n_spin_subsectors, Lx, Ly)
    for si in s:
        for sj in si:
            printr(sj, flush=True)

if hasattr(vs, "samples"):
    s = vs.samples.reshape(-1, vs.hilbert.size)
    stest = np.array([0]*vs.hilbert.physical.size).reshape(vs.hilbert.physical.n_spin_subsectors, -1)
    stest[:, :vs.hilbert.physical.n_fermions_per_spin[0]] = 1
    stest = stest.reshape(-1)
    stest = jnp.concatenate([stest, stest[::-1]], axis=-1)
    s = jnp.concatenate([stest[None,...], s[1:]])
    lvs = vs.log_value(s)
    s_flip = jnp.split(s, 2, axis=-1)
    s_flip = jnp.concatenate([s_flip[1], s_flip[0]], axis=-1)
    printr("Evaluate flip")
    lvs_flip = vs.log_value(s_flip)
    symm_pa = np.allclose(lvs, lvs_flip)
    printr("PHYSICAL-AUXILIARY SYMMETRIC?", symm_pa)
    if not symm_pa:
        printr(lvs_flip - lvs, np.sort(lvs_flip - lvs))

# -------------

printr("Set it back", flush=True)
vs.parameters = orig_params
if not cfg.fullsum:
    vs.chunk_size = model_cfg.chunk_size

if th_cfg.sep_init:
    n_iters = th_cfg.sep_init_n_iters
    div_factor = 1000
    lr_schedule = optax.schedules.cosine_onecycle_schedule(n_iters, 1e-4, pct_start=0.75, div_factor=div_factor, final_div_factor=10/div_factor)
    
    # lr_schedule = th_cfg.lr
    optimizer = nk.optimizer.Sgd(lr_schedule)
    diag_shift = 1e-1 #th_cfg.diag_shift
    min_sr = None
    preconditioner = None    
    if hasattr(vs, "samples"):
        solver = cholesky
        min_sr = minSR(vs, solver=solver, diag_shift=diag_shift, use_ntk=True, chunk_size=model_cfg.chunk_size_bwd, method=str(th_cfg.minsr_method))
        printr("Compressing a few steps sep_init with minSR",min_sr,  flush=True)   
    else:
        qgt = nk.optimizer.qgt.QGTJacobianDense
        preconditioner = nk.optimizer.SR(qgt, diag_shift=diag_shift)
    
    printr("Scheduled SGD = ", optimizer)
    printr("min_sr = ", min_sr, flush=True)

    # comp_log_path = os.path.join(exp_folder, "comp")

    printr("Create fidelity optimizer and optimize", flush=True)
    from fidelity.src.driver import InfidelityOptimizer
    from src.initialization_selection import select_initialization_optimizer
    sep_optimizer = select_initialization_optimizer(th_cfg.sep_init_optimizer, opt, optimizer)
    printr("Separate initialization optimizer:", th_cfg.sep_init_optimizer, sep_optimizer, flush=True)
    fid_opt = InfidelityOptimizer(
        vs0,
        sep_optimizer,
        variational_state=vs,
        preconditioner=preconditioner,
        min_sr_conditioner=min_sr,
        is_unitary=True,
        n_sigma_check=3,
        n_redo=4,
        reestimate_bt=True, 
        real_part=True,
        # clip=th_cfg.clip,
        # vstate_sampler=vs_is,
    )

    # print_mpi(vs.expect_and_grad(mf_ham_phys)[1])
    from fidelity.src.utils import TrackBestModel
    tracker = TrackBestModel(upper_value=False, absolute_value=True)
    if cfg.previous_job_id is None:
        fid_opt.run(
            n_iter=n_iters,
            # out=comp_log_path,
            callback=tracker,
        )
        best_step, best_loss, best_variables = tracker.get_best_step()
        printr("Best step = ", best_step, "with infidelity = ", best_loss, flush=True)
        vs.parameters = fid_opt.state.parameters
        if th_cfg.restore_best_init:
            from src.initialization_selection import restore_best_initialization
            restore_best_initialization(vs, best_variables)
            printr("Restored best observed initialization variables; validate with independent samples", flush=True)
        elif th_cfg.restore_last_accepted_init:
            from src.initialization_selection import restore_last_accepted_initialization
            restore_last_accepted_initialization(vs, fid_opt)
            printr("Restored last accepted initialization variables; validate with independent samples", flush=True)
    else:
        printr("Skip initial optimization to reduce time, given previous job id")

# +
# x = vs.samples.reshape(-1, vs.hilbert.size)
# y1 = vs.log_value(x)
# y2 = vs0.log_value(x)
# plt.scatter(y1.real, y2.real)
# -

if not do_vmc and not th_cfg.implicit:
    printr("Compute the qgt to store it")
    _qgt = nk.optimizer.qgt.QGTJacobianDense(diag_shift=None, holomorphic=holomorphic)
    _S = vs.quantum_geometric_tensor(_qgt).to_dense()
    assert _S.ndim == 2, f"got {_S.shape}"
    _s2 = np.linalg.eigh(_S)[0].ravel()
    if is_root_node():
        # before we start, we dump the qgt
        printr("Now also save the QGT")
        qgt_output_name = os.path.join(exp_folder, "qgt.log")
        with open(qgt_output_name, 'w') as file:
            json.dump({
                "s2": _s2.tolist(), 
                # "S" : _S.tolist(),
                # "params": tree_size_cumsum(vs.parameters)
            }, file)
    
    if not use_mpi and mymac:
        plt.scatter(np.arange(_s2.size), _s2[::-1])
        plt.ylabel("QGT spectrum")
        plt.yscale('log')
        plt.ylim(1e-10, None)
        plt.show()


def _plot_result(step_nr, log_data, driver):
    if not mymac or not hi.is_indexable:
        return True
    from src.driver.utils import make_Ustate
    # if step_nr != args.n_iter-1:
    if step_nr not in [0, args.n_iter-1]:
        return True
    U = driver._op._U
    v_state = driver.state.to_array()
    v_target = make_Ustate(driver._op._target, op=U, normalize=True)
    plt.figure(figsize=(20, 6))
    plt.title(str(step_nr))
    plt.bar(np.arange(v_state.size), np.abs(v_state), label="state", alpha=0.5)
    plt.bar(np.arange(v_target.size), np.abs(v_target), label="target", alpha=0.5)
    plt.legend()
    plt.show()

    diff = np.abs(np.abs(v_state) - np.abs(v_target))
    idxs = np.argsort(diff)[::-1][:5]
    for idx in idxs:
        printr(diff[idx])
        x = driver.state.hilbert.all_states()[idx]
        printr(np.split(x, 2, axis=-1)[0])
        printr(np.split(x, 2, axis=-1)[1])
        printr("-"*10)
    return True

printr("MODEL STATE = ", vs.model_state, flush=True)

# +
# vs.reset()
# vs.n_samples *= 10
# x = vs.samples.reshape(-1, vs.hilbert.size)
# vs.n_samples /= 10 
# idxs = vs.hilbert.states_to_numbers(x)
# y = vs.log_value(x)
# plt.plot(y)
# -



# vs.n_samples

# y_all = vs.log_value(vs.hilbert.all_states())
# print(y_all.shape)
# y_all = jnp.exp(2*y_all.real)
# y_all /= jnp.sum(y_all)

# yc = np.bincount(idxs)
# yc /= jnp.sum(yc)
# yc;

# np.min(y_all)

# plt.plot(y_all, y_all)
# plt.scatter(y_all, yc)
# plt.yscale('log')
# plt.xscale('log')

# vs.sampler_state.acceptance

# assert False

from fidelity.src.optimizer import smooth_svd
from fidelity.src.callback import (
    nans_callback, 
    # variance_target_callback, 
    gradient_norm_callback, 
    grad_norms_callback, 
    variable_norm_callback,
    # adapt_sweep_size_callback
    # nans_callback, variance_target_callback, 
    # gradient_norm_callback, grad_norms_callback, r2_callback,
    # adapt_sweep_size_callback
)

# + editable=true slideshow={"slide_type": ""}
tevo_log_path = os.path.join(exp_folder, "tevo")
checkpoint_folder1 = os.path.join(exp_folder, "checkpoints_part1")
checkpoint_folder2 = os.path.join(exp_folder, "checkpoints_part2")
prev_checkpoint_folder1 = None
prev_checkpoint_folder2 = None

# skip_first = False
if cfg.previous_job_id is not None:
    prev_checkpoint_folder1 = os.path.join(prev_exp_folder, "checkpoints_part1")
    prev_checkpoint_folder2 = os.path.join(prev_exp_folder, "checkpoints_part2")
    printr("Previous checkpoint folders")
    printr(prev_checkpoint_folder1)
    printr(prev_checkpoint_folder2)
    # prev_tevo_log_path = os.path.join(prev_exp_folder, "tevo")
    # if th_cfg.load_chpt is None: # don't overwrite
    #     th_cfg.load_chpt = prev_tevo_log_path
    # # put reasoning if we're in step 2
    # prev_tevo_log_path2 = prev_tevo_log_path + "_part2"
    # if os.path.isfile(prev_tevo_log_path2):
    #     skip_first = True
    # if th_cfg.load_chpt2 is None:
    #     th_cfg.load_chpt2 = prev_tevo_log_path2
    # we now copy everything


    # prev_tevo_log_path = os.path.join(prev_exp_folder, "tevo")
    # if th_cfg.load_chpt is None: # don't overwrite
    #     th_cfg.load_chpt = tevo_log_path
    # else:


    # # put reasoning if we're in step 2
    # tevo_log_path2 = tevo_log_path + "_part2"
    # prev_tevo_log_path2 = prev_tevo_log_path + "_part2"
    # if os.path.isfile(prev_tevo_log_path2):
    #     skip_first = True
    # if th_cfg.load_chpt2 is None:
    #     th_cfg.load_chpt2 = tevo_log_path2
    # else:



# dt = args.dt / np.max(np.abs([Vt, Ut, Vextt]))
# dt = th_cfg.dt / np.max(np.abs([Vt])) # this messes things up in our tre-tVMC integration scheme!
dt = th_cfg.dt / 2
dt_max = dt * 4
dt_min = dt / 4


    
printr("dt = ", dt)
integrator = nkx.dynamics.Heun(dt)
# integrator = nkx.dynamics.RK23(dt=dt, adaptive=True, rtol=1e-5, dt_limits=(dt/100, dt))

# from src.callback import acceptance_callback, EarlyStopping, EarlyStoppingEMA, global_rule_callback, variable_norm_callback

def _time_callback(step, log_data, driver):
    log_data["current_time"] = str(datetime.now())
    return True

run_kwargs = {}
if th_cfg.exact_dynamics:
    te = ExactDynamics(
        vs.hilbert,
        work_op,
        vs.to_array(),
        integrator,
        t0=0.0,
        propagation_type='imag',
        error_norm="euclidean",
        sparse=True,
    )
    printr("Run exact dynamics", flush=True)
elif th_cfg.implicit:
    inner_cbs = []
    def _save_prefac_nmf_cb(step_nr, log_data, driver):
        if "prefac_nmf" in driver.state.parameters:
            log_data["prefac_nmf"] = driver.state.parameters["prefac_nmf"]
        return True
    inner_cbs.append(_save_prefac_nmf_cb)
    
    # inner_cbs.append(_plot_result)
    # inner_cbs.append(acceptance_callback)
    if th_cfg.save_info:
        inner_cbs.append(variable_norm_callback)
        inner_cbs.append(gradient_norm_callback)
        inner_cbs.append(grad_norms_callback)
    # inner_cbs.append(global_rule_callback)
    # if args.adaptive_sweeps:
    #     inner_cbs.append(adapt_sweep_size_callback(every=100, base_fac=args.sweep_fac))

    # THIS ONE LAST!
    # if args.target_loss is not None:
    #     inner_cbs.append(EarlyStopping(args.target_loss))
    # if not args.fullsum and hi.is_indexable:
    #     inner_cbs.append(exact_infidelity_callback)
        
    # if args.loss_conv_es:
    #     inner_cbs.append(EarlyStoppingEMA(patience=100, skip_first_n=100, alpha=0.95, logspace=True))

    # diff = te.state.to_array(normalize=True)-Ustate_t_new
    # idxs = np.argsort(np.abs(diff))[::-1][:3]
    # for idx in idxs:
    #     lar = vs.hilbert.all_states()[idx,:]
    #     for l in np.split(lar, 2, axis=-1):
    #         print_mpi(l)
    #     print_mpi(diff[idx])
    #     print_mpi("-")
    # plt.scatter(np.arange(hid.n_states), diff, alpha=0.4, label="diff")
    # plt.legend()
    # plt.show()

    def first_step_long_iter(driver):
        proj_count, step_count, t = driver._proj_counter, driver._step_count, driver.t
        printr("Checking number of iters:", t, step_count, proj_count, flush=True)
        from src.l4_schedule import later_projection_iterations
        historical_count = later_projection_iterations(
            th_cfg.l4_historical_projection_settings, t, th_cfg.n_iters, driver is te)
        if historical_count is not None:
            return historical_count
        if th_cfg.l4_fig1a_schedule or th_cfg.l4_fig1c_first_pct is not None:
            from src.l4_schedule import fig1a_projection_iterations
            fig1a_count = fig1a_projection_iterations(t, step_count, th_cfg.n_iters)
            if fig1a_count is not None:
                return fig1a_count
        if th_cfg.compress:
            return th_cfg.n_iters
        elif np.isclose(t, 0):
            printr("Detected step t=0", flush=True)
            from src.projection_iterations import initial_projection_iterations
            n_iters = initial_projection_iterations(
                th_cfg.n_iters, th_cfg.n_iters_first, proj_count,
                th_cfg.l4_first_step_second_iters
            )
            printr("Running initial projection for", n_iters, "iterations", flush=True)
            return n_iters
        elif step_count == 0:
            # run slightly longer here, since we restart te2, or just restart in general.
            printr("Running 2 times as long (restarting te2)", flush=True)
            return int(th_cfg.n_iters*3)
        elif driver.t <= beta/2: # temporary
            return int(th_cfg.n_iters*1.2)
        else:
            return th_cfg.n_iters
        
    def maybe_remove_vstate_sampler(step_nr, log_data, driver):
        if not th_cfg.imp_sampling:
            return True
        # b = driver.t * 2
        # if b >= imp_sampling_beta:
        #     driver.method_kwargs["vstate_sampler"] = None
        return True
        
    # also run hot more the first time, since this might be a big change
    n_burn_in_default = 3
    def n_burn_in_fn(driver):
        proj_count, step_count, t = driver._proj_counter, driver._step_count, driver.t
        if th_cfg.l4_historical_warmup:
            from src.l4_schedule import l4_warmup_cycles
            return l4_warmup_cycles(t, proj_count, th_cfg.compress)
        if th_cfg.compress:
            return n_burn_in_default
        elif np.isclose(t, 0) and proj_count == 0:
            printr("Detected step t=0 and proj_count=0 (burn in longer)", flush=True)
            printr("Running hot a bit longer than normal!", flush=True)
            return 5
        else:
            return n_burn_in_default
    

    from fidelity.src.propagator import TREGenerator
    from fidelity.src.driver import QDynamics
    from fidelity.src.callback import IterationOverlap

    
    tevo_generator = TREGenerator(hid, work_op, order=th_cfg.tre_order)
    
    
    from fidelity.src.driver.qdynamics import VarianceAdaptiveDt
    dt_adaptive_fn = None
    if th_cfg.dt_Ic is not None:
        printr("Using adaptive dt:", th_cfg.dt_Ic)
        if th_cfg.dt_Ic > 0:
            dt_adaptive_fn = VarianceAdaptiveDt(Ic=th_cfg.dt_Ic, dtmax=dt_max, dtmin=dt_min, ceil_digit=3)
        else: # to indicate we must estimate ourselves
            dt_adaptive_fn = VarianceAdaptiveDt(dt0=dt, dtmax=dt_max, dtmin=dt_min, ceil_digit=3)

    optimizer = nk.optimizer.Sgd(th_cfg.lr)
    def optimizer_fn(driver, n_iter):
        """ First step goes a bit slower. """
        proj_counter, step_count, t = driver._proj_counter, driver._step_count, driver.t
        if th_cfg.l4_fig1c_first_pct is not None:
            from src.l4_schedule import fig1c_learning_rate
            return nk.optimizer.Sgd(fig1c_learning_rate(
                th_cfg.lr, n_iter, t, proj_counter, th_cfg.l4_fig1c_first_pct))
        from src.l4_schedule import work_learning_rate
        schedule = work_learning_rate(th_cfg.l4_constant_schedule, th_cfg.lr, n_iter, t, proj_counter,
                                      th_cfg.l4_fig1a_schedule)
        return nk.optimizer.Sgd(schedule)
    
    def get_diag_shift_schedule(beta, n_iters, first_step=False):
        if th_cfg.l4_fig1c_first_pct is not None:
            from src.l4_schedule import fig1c_diagonal_shift
            return fig1c_diagonal_shift(beta, n_iters, first_step, Vt, th_cfg.diag_shift)
        start_value = 1e-2
        end_value = th_cfg.diag_shift
        sqrt_U = np.sqrt(max(min(np.abs(Vt), 4.0), 0.1))
        if th_cfg.imp_sampling:
            if first_step:
                start_value = 1e-1
                transition_begin = int(np.rint(0.1*n_iters)) # start immediately
                transition_end = int(np.rint(0.3*n_iters))
            elif beta < 1/sqrt_U: # keep it simpler in this case.
                transition_begin = int(np.rint(0.1*n_iters)) # start immediately
                # transition_end = int(np.rint(0.2*n_iters))            
                transition_end = int(np.rint(0.6*n_iters))            
            elif beta < 2/sqrt_U: # keep it simpler in this case.
                start_value = 1e-1
                transition_begin = int(np.rint(0.3*n_iters)) # start immediately
                transition_end = int(np.rint(0.6*n_iters))
            else:
                end_value = max(end_value, 1e-4)
                transition_begin = int(np.rint(0.3*n_iters)) # start immediately
                transition_end = int(np.rint(0.5*n_iters))            
        else:
            if first_step:
                start_value = 1e-1
                transition_begin = int(np.rint(0.1*n_iters)) # start immediately
                transition_end = int(np.rint(0.3*n_iters))
            elif beta < (0.5 if th_cfg.l4_fig1a_schedule else 0.1):
                transition_begin = int(np.rint(0.1*n_iters)) # start immediately
                transition_end = int(np.rint(0.2*n_iters))
            elif beta < 0.5:
                transition_begin = int(np.rint(0.1*n_iters)) # start immediately
                transition_end = int(np.rint(0.6*n_iters))
            #     transition_begin = int(np.rint(0.1*n_iters)) # start immediately
            #     transition_end = int(np.rint(0.2*n_iters))
            elif beta < 1.0:
                # I will take this even larger. Not sure if this is a good idea...
                # we assume that at low temperature, the diag shift needs to be higher
                transition_begin = int(np.rint(0.4*n_iters))
                transition_end = int(np.rint(0.8*n_iters))
            else:
                if not th_cfg.l4_fig1a_schedule:
                    end_value = max(end_value, 1e-4)
                # I will take this even larger. Not sure if this is a good idea...
                # we assume that at low temperature, the diag shift needs to be higher
                transition_begin = int(np.rint(0.4*n_iters))
                transition_end = int(np.rint(0.8*n_iters))
        delta_value = end_value / start_value        
        transition_range = transition_end - transition_begin
        printr("diag_shift props:", start_value, end_value, transition_begin, transition_end, flush=True)
        diag_schedule = optax.schedules.exponential_decay(start_value, transition_range, delta_value, transition_begin=transition_begin, end_value=end_value)
        return diag_schedule 
    
    def change_diag_shift_callback(step_nr, log_data, driver):
        proj_counter, step_count, t = driver._proj_counter, driver._step_count, driver.t
        beta = 2*t
        n_iters = first_step_long_iter(driver)
        first_step = False
        # if step_count == 0 and proj_counter == 0 and np.isclose(t, 0):
        # ONLY AT op=0 and t=0
        # note that we take different schedules for n_iters and for the diag shift...
        if np.isclose(t, 0) and proj_counter == 0:
            first_step = True
        conditioner_name = ("minSR" if driver.min_sr_conditioner is not None else
                            "SR" if driver.preconditioner is not None else "no conditioner")
        printr("Changing diag shift of", conditioner_name, n_iters, "at", t, step_count, proj_counter, flush=True)
        schedule = get_diag_shift_schedule(beta, n_iters, first_step=first_step)
        from src.l4_schedule import selected_shift
        schedule = selected_shift(th_cfg.l4_constant_schedule, driver is te, th_cfg.diag_shift,
                                  schedule, th_cfg.l4_historical_projection_settings)
        if th_cfg.l4_historical_projection_settings and driver is not te:
            printr('Using explicit L4 constant cooling diagonal shift:', schedule, flush=True)
        if th_cfg.l4_constant_schedule and driver is te:
            printr('Using explicit L4 constant work-stage diagonal shift:', schedule, flush=True)
        if driver.min_sr_conditioner is not None:
            driver.min_sr_conditioner.diag_shift = schedule
        elif driver.preconditioner is not None:
            driver.preconditioner.diag_shift = schedule
        return True
    
    def samples_dumper_callback(step_nr, log_data, driver):
        if th_cfg.dump_samples_every_beta is None:
            return True
        b = 2*driver.t
        n_steps = b / th_cfg.dump_samples_every_beta
        sample_folder = os.path.join(exp_folder, "samples")
        os.makedirs(sample_folder, exist_ok=True)
        if np.isclose(n_steps, np.rint(n_steps), atol=1e-3):
            dump_samples(b, folder=sample_folder, n_samples=th_cfg.n_samples_dump)
        return True
        
    diag_shift = th_cfg.diag_shift
    preconditioner = None
    min_sr = None

    if vs.n_parameters <= 10 or not hasattr(vs, "samples"): 
        solver = cg
        qgt = nk.optimizer.qgt.QGTJacobianDense
        diag_scale = 1e-10
        # if th_cfg.block_sr:
        #     solver = block_solver(solver, vs.parameters)
        preconditioner = nk.optimizer.SR(qgt, diag_shift=diag_shift, diag_scale=diag_scale, holomorphic=holomorphic, solver=solver)
    else:
        if th_cfg.solver is None or th_cfg.solver == 'svd':
            linear_solver_fn = netket.optimizer.solver.svd
        elif th_cfg.solver == 'cholesky':
            linear_solver_fn = netket.optimizer.solver.cholesky
        elif th_cfg.solver == 'lu' or th_cfg.solver == 'solve':
            linear_solver_fn = netket.optimizer.solver.solve
        elif th_cfg.solver == 'cg':
            linear_solver_fn = jax.scipy.sparse.linalg.cg
        else:
            raise ValueError("Unknown solver: ", th_cfg.solver)
        printr("Solver string = ", th_cfg.solver, flush=True)
        printr("Solver = ", linear_solver_fn, flush=True)
        printr("minSR method = ", th_cfg.minsr_method, flush=True)
        # solver = cholesky
        min_sr = minSR(
            vs, 
            solver=linear_solver_fn, 
            diag_shift=diag_shift, 
            use_ntk = True, 
            chunk_size=model_cfg.chunk_size_bwd, 
            method=str(th_cfg.minsr_method),
            momentum=th_cfg.momentum,
            adaptive=th_cfg.adaptive,
            proj_reg=th_cfg.proj_reg,
        )
        
    printr("opt = ", optimizer)
    printr("sr = ", preconditioner)
    printr("min_sr = ", min_sr, flush=True)

    random_noise_qd = partial(random_noise_callback, prefac_nmf=th_cfg.prefac_nmf)
    if th_cfg.compress or th_cfg.load_comp:
        random_noise_qd = None # we did this already
    if th_cfg.l4_initial_prefac_reset:
        from src.l4_initial_prefactor import reset_first_work_prefactor
        random_noise_qd = partial(reset_first_work_prefactor, value=th_cfg.prefac_nmf)
        printr('Opt-in L4 initial work prefactor reset:', th_cfg.prefac_nmf, flush=True)
        
    if th_cfg.target_infidelity is not None:
        # watch out with this... NEVER reset explicitly!
        printr("Cutting infidelity at:", th_cfg.target_infidelity, flush=True)
        cb = nk.callbacks.ConvergenceStopping(
            th_cfg.target_infidelity, smoothing_window=10, patience=10, 
        )
        inner_cbs.append(cb)
    if cfg.fullsum:
        from fidelity.src.bias_callback import StoreGradientBiasCallback
        cb = StoreGradientBiasCallback(max=-1, min=-5, step=1, base=10.0, hilbert=vs.hilbert)
        print("Computing bias of the fidelity gradients...", cb.cutoffs, flush=True)
        inner_cbs.append(cb)
        
    run_kwargs = {
        **run_kwargs, 
        "n_iter" : first_step_long_iter,
        "show_inner_progress" : th_cfg.verbose >= 2,
        "out_inner" : tevo_log_path,
        "inner_callback" : inner_cbs,
        "checkpoint_prefix" : checkpoint_folder1,
        "callback" : [maybe_remove_vstate_sampler, _save_prefac_nmf_cb, change_diag_shift_callback, samples_dumper_callback, _time_callback],#, IterationOverlap(vs)],
    }

    method_kwargs = {
        # "save_aux" : th_cfg.save_info,
        "save_aux" : True,
        "log_weight_diagnostics": th_cfg.log_weight_diagnostics,
        "long_chain_warmup": th_cfg.l4_long_chain_warmup,
        "rollback_warmups": th_cfg.l4_rollback_warmups,
        "n_sigma_check":4, 
        "n_redo" : 5, 
        "real_part" : True, 
        "reestimate_bt":th_cfg.reestimate_bt, 
        "ncut" : th_cfg.ncut, 
        "clip" : th_cfg.clip,
        "imp_y_psi":th_cfg.imp_y_psi,
        "resample_y_every":th_cfg.resample_y_every,
        # "cv_coeff" : 0,
        "blur":th_cfg.blur,
    }
    if th_cfg.imp_sampling:
        print("IMPORTANCE SAMPLING", flush=True)
        method_kwargs["vstate_sampler"] = vs_is
        method_kwargs["evolving_sampler"] = True
    printr("Method kwargs = ", method_kwargs, flush=True)
    
    # jax.config.update("jax_log_compiles", True)

    te = QDynamics(
        work_op,
        vs,
        dt, #/ 2, # temporary
        seed=derive_seed(cfg.seed, "work-dynamics"),
        t0=0.0,
        propagation_type='imag',
        optimizer = optimizer,
        optimizer_fn = optimizer_fn,
        n_samples_obs=th_cfg.n_samples_obs,
        initial_state=vs0,
        # Construct a generator when a nondefault Taylor order is requested.
        tevo_generator=tevo_generator if th_cfg.tre_order != 2 else None,
        preconditioner = preconditioner,
        min_sr_conditioner = min_sr,
        random_noise=random_noise_qd,
        projection_convergence_reset=th_cfg.projection_convergence_reset,
        method_kwargs=method_kwargs,
        n_burn_in=n_burn_in_fn,
        burn_state_as_target=th_cfg.l4_historical_warmup,
        # adaptive_dt_fn=dt_adaptive_fn, # let's not do it in the first step (?)
        reuse_dthetadt=th_cfg.reuse_dthetadt,
        save_uchpt_every=th_cfg.save_uchpt_every,
    )
    # if not cfg.force_restart and th_cfg.load_chpt is not None:
    #     printr("Checking if we left off somewhere with the dynamics in folder = ", th_cfg.load_chpt)
    #     te.reinitialize_from_checkpoint(th_cfg.load_chpt, tmax=th_cfg.chpt_tmax, final_t=beta/2)
    if not cfg.force_restart and prev_checkpoint_folder1 is not None:
        printr("Checking if we left off somewhere with the dynamics in folder = ", prev_checkpoint_folder1)
        te.reinitialize_from_ucheckpoint(prev_checkpoint_folder1, tmax=th_cfg.chpt_tmax, final_t=beta/2)
    printr(te.state, flush=True)
    printr(te.method_kwargs.get("vstate_sampler", None))
    printr(te, flush=True)
else:
    # in this case we can only add some noise to get it started...
    printr("Adding random noise to the non-mf variables to get a gradient", flush=True)
    if not (th_cfg.compress or th_cfg.load_comp):
        vs.parameters = add_random_noise_prefac(tmp, vs.parameters, prefac_nmf=th_cfg.prefac_nmf)
    te = nkx.driver.TDVP(
        work_op,
        variational_state=vs,
        ode_solver=integrator,
        t0=0.0,
        propagation_type='imag',
        qgt=nk.optimizer.qgt.QGTJacobianDense(holomorphic=holomorphic, diag_shift=0),
        linear_solver=partial(smooth_svd, acond=th_cfg.diag_shift, rcond=1e-11),
        error_norm="qgt",
    )
    printr("Run TDVP!", flush=True)
# -

printr("vs = ", vs)
printr("n_parameters = ", vs.n_parameters)

# +
# for k, o in obs_doubled.items():
#     print_mpi(k, " -> ", vs.expect(o))
# -
# printr("DUMP SAMPLES AT INFINITE T APPROX", flush=True)
# dump_samples(0, tevo_log_path)

# +
# print_mpi("Probably holomorhpic?", nk.utils.is_probably_holomorphic(vs._apply_fun, vs.parameters, vs.samples, vs.model_state))

# + editable=true slideshow={"slide_type": ""}
# jax.config.update('jax_log_compiles', True)

# +
json_log = FidelityJsonLog(tevo_log_path, save_params_every=1, write_every=1, verbose=False, autoflush_cost=0)


last_iter = None
if cfg.previous_job_id is not None:
    # meaning we're rerunning
    json_log, last_iter = load_and_update_dynamics_json_logger(json_log)
loggers = [
    # logger,
    # MyHFD5Log(tevo_log_path, save_params_every=1, save_params=True, mode=h5_mode),
    json_log,
    # alternative: checkpointing
    # nk.logging.StateLog(os.path.join(tevo_log_path, "states"), save_every=1), # this one checks where we left off
]

# +
# json_log.data
# -

vs.model_state

# +
# jax.config.update("jax_debug_nans", False)
# jax.config.update("jax_disable_jit", True)
# -
# if hasattr(vs, "samples"):
#     x = vs.samples
# else:
#     x = vs.hilbert.all_states()
# printr("holo? ", nk.utils.is_probably_holomorphic(vs._apply_fun, vs.parameters, x, model_state=vs.model_state), flush=True)


printr("model state = ", vs.model_state, flush=True)

vs.n_parameters

# + editable=true slideshow={"slide_type": ""}
# perform the time-evolution saving the observable Sx at every `tstop` time
printr("Tevo folder was:", tevo_log_path, flush=True)
printr("Start tevo", te, flush=True)
# if mpi.node_number < 3:
#     print_mpi("NODE READY:", mpi.node_number, flush=True)

# following makes warnings throw an error
# import warnings
# warnings.filterwarnings("error")

# with nk.utils.timing.Timer() as timer_obj:
#     print_mpi("Timing expect and grad on the operator", flush=True)
#     vs.reset()
#     _, _ = vs.expect_and_grad(work_op)
# print_mpi("Timing:\n", timer_obj, flush=True)
# print_mpi("Showing sharding info", flush=True)
# if hasattr(vs, "samples"):
#     jax.debug.visualize_array_sharding(vs.samples.reshape(-1, hi.size))

# print("Expect = ", vs.expect(te.operator(0)), mpi.node_number, jax.process_index(), flush=True)
# print("Expect2 = ", te.state.expect(te.operator(0)), mpi.node_number, jax.process_index(), flush=True)
# print("Expect3 = ", te.target_state.expect(te.operator(0)), mpi.node_number, jax.process_index(), flush=True)
# print("PROCESS:", mpi.node_number, jax.process_index(), flush=True)

# with nk.utils.timing.Timer() as dyn_timer_obj: # timing slows down
# if te.t >= beta / 2 or np.isclose(te.t, beta/2) or skip_first:
#     print_mpi("Skipping first time evolution, since we are beyond beta/2", te.t)
# else:


te.run(
    T=beta/2 - te.t, # correct to avoid going too long
    out=loggers,
    obs=obs_doubled,
    show_progress=True,
    # checkpoint_prefix=checkpoint_folder1, # moved to runkwargs
    # show_inner_progress=True,
    **run_kwargs,
)
# print_mpi("Thermal timing:\n", dyn_timer_obj, flush=True)
# +
# x = vs_is.samples.reshape(-1, vs_is.hilbert.size)
# y = vs_is.log_value(x)
# y2 = vs.log_value(x)
# plt.plot(y, y)
# plt.scatter(y, y2)
# plt.xlabel("vs_is")
# plt.ylabel("vs")
# plt.show()
# -

dump_samples(beta, tevo_log_path)

printr("\n")
printr("*"*100)
printr("FINISHED PART 1 OF THERMAL")
printr("*"*100)
printr("\n", flush=True)

final_op = ThermofieldDoubledOperatorJax(op=ham_t)
final_op._setup()
final_op

# +
tevo_log_path2 = tevo_log_path + "_part2"
printr("Tevo2 folder:", tevo_log_path2, flush=True)

if beta_final is not None:
    
    if th_cfg.exact_dynamics:
        te2 = ExactDynamics(
            vs.hilbert,
            final_op,
            te.state, # WATCH OUT: vs DOESN'T CHANGE HERE!
            integrator,
            t0=beta/2, 
            propagation_type='imag',
            error_norm="euclidean",
            sparse=True,
        )
        printr("Run exact dynamics", flush=True)
    elif th_cfg.implicit:
        printr("Running implicit", flush=True)
        
        from fidelity.src.driver.qdynamics import VarianceAdaptiveDt
        dt_adaptive_fn = None
        if th_cfg.dt_Ic is not None:
            printr("Using adaptive dt: Ic = ", th_cfg.dt_Ic)
            if th_cfg.dt_Ic > 0: 
                dt_adaptive_fn = VarianceAdaptiveDt(Ic=th_cfg.dt_Ic, dtmax=dt_max, dtmin=dt_min, ceil_digit=3)
            else: # to indicate we must estimate ourselves
                dt_adaptive_fn = VarianceAdaptiveDt(dt0=dt, dtmax=dt_max, dtmin=dt_min, ceil_digit=3)

        te2 = QDynamics(
            final_op,
            vs,
            dt,
            seed=derive_seed(cfg.seed, "cooling-dynamics"),
            t0=beta/2, # FIX: use last time from previous run
            propagation_type='imag',
            optimizer = optimizer,
            tevo_generator=(TREGenerator(hid, final_op, order=th_cfg.tre_order)
                            if th_cfg.tre_order != 2 else None),
            n_samples_obs=th_cfg.n_samples_obs,
            preconditioner = preconditioner,
            min_sr_conditioner = min_sr,
            random_noise=None, # random_noise_qd
            projection_convergence_reset=th_cfg.projection_convergence_reset,
            method_kwargs=method_kwargs,
            adaptive_dt_fn=dt_adaptive_fn, 
            n_burn_in=10 if th_cfg.l4_historical_warmup else n_burn_in_default,
            burn_state_as_target=th_cfg.l4_historical_warmup,
            reuse_dthetadt=th_cfg.reuse_dthetadt,
            save_uchpt_every=th_cfg.save_uchpt_every,
        )
        # make sure target state is initialized.
        if hasattr(te.target_state, "samples"):
            _ = te.target_state.samples
        # important to take this one to avoid needing to burn in again with other samples
        # te2.target_state = copy.copy(te.target_state)
        te2.target_state = te.target_state
        if hasattr(te.target_state, "samples"):
            te2.target_state.reset()
            _ = te2.target_state.samples
        # if not cfg.force_restart and th_cfg.load_chpt2 is not None:
        #     printr("Checking if we left off somewhere with the dynamics in folder = ", th_cfg.load_chpt2)
        #     te2.reinitialize_from_checkpoint(th_cfg.load_chpt2, n_hot=20, tmax=th_cfg.chpt_tmax)
        if not cfg.force_restart and prev_checkpoint_folder2 is not None:
            printr("Checking if we left off somewhere with the dynamics (part 2) in folder = ", prev_checkpoint_folder2)
            te2.reinitialize_from_ucheckpoint(prev_checkpoint_folder2, tmax=th_cfg.chpt_tmax)
        printr(te2.state, flush=True)
        printr(te2.method_kwargs.get("vstate_sampler", None))
    else:
        te2 = nkx.driver.TDVP(
            final_op,
            variational_state=vs,
            ode_solver=integrator,
            t0=beta/2,
            propagation_type='imag',
            qgt=nk.optimizer.qgt.QGTJacobianDense(holomorphic=holomorphic, diag_shift=0),
            linear_solver=partial(smooth_svd, acond=th_cfg.diag_shift, rcond=1e-11),
            error_norm="qgt",
        )
        printr("Run TDVP!", flush=True)

# -
if beta_final is not None:
    # _h5path2 = f'{tevo_log_path2}.h5'
    # if cfg.force_restart and os.path.isfile(_h5path2):
    #     os.remove(_h5path2)
    # loggers2 = [
    #     # logger,
    #     MyHFD5Log(tevo_log_path2, save_params_every=1, save_params=True, mode=h5_mode),
    #     nk.logging.JsonLog(tevo_log_path2, save_params_every=1, write_every=1),
    #     nk.logging.StateLog(os.path.join(tevo_log_path2, "states"), save_every=1),
    # ]    
    json_log2 = FidelityJsonLog(tevo_log_path2, save_params_every=1, write_every=1, autoflush_cost=0)

    last_iter2 = None
    if cfg.previous_job_id is not None:
        # meaning we're rerunning
        json_log2, last_iter2 = load_and_update_dynamics_json_logger(json_log2)
    loggers2 = [
        # logger,
        # MyHFD5Log(tevo_log_path, save_params_every=1, save_params=True, mode=h5_mode),
        json_log2,
        # nk.logging.StateLog(os.path.join(tevo_log_path2, "states"), save_every=1), # this one checks where we left off
    ]
    
    # def sample_dumper(step_nr, log_data, driver):
    #     Ts_list = np.array([1/beta, 0.1, 0.2, 0.25, 0.4, 0.5, 0.55, 0.75, 1, 2, 2.5, 4, 5, 10, 20, 1/beta_final])
    #     betas_list = 1/Ts_list
    #     current_beta = driver.t * 2
    #     dbeta = dt * 2
    #     in_interv = (current_beta - dbeta / 2 <= Ts_list) & (Ts_list <= current_beta + dbeta / 2)
    #     printr(in_interv, current_beta, betas_list, current_beta - dbeta / 2 <= Ts_list, Ts_list <= current_beta + dbeta / 2)
    #     if not np.any(in_interv):

    #     idx = np.where(in_interv)[0][0]
    #     dump_beta = betas_list[idx]
    #     printr("dump_beta = ", dump_beta)
    #     dump_samples(dump_beta, tevo_log_path2)
    #     return True        
    
    cbs = run_kwargs.get("callback", None)
    run_kwargs2 = {**run_kwargs}
    run_kwargs2["checkpoint_prefix"] = checkpoint_folder2
    
    # if cbs is None:
    #     run_kwargs2["callback"] = [sample_dumper]
    # elif isinstance(cbs, list):
    #     run_kwargs2["callback"].append(sample_dumper)
    # else:
    #     run_kwargs2["callback"] = [cbs, sample_dumper]

    # if "n_iter" in run_kwargs2.keys():
    #     run_kwargs2["n_iter"] = th_cfg.n_iters
        
        
    te2.run(
        # T=beta_final/2 - beta/2, # correct to avoid going too long
        T=beta_final/2 - te2.t, # correct to avoid going too long
        out=loggers2,
        obs=obs_doubled,
        show_progress=True,
        # show_inner_progress=True,
        **run_kwargs2,
    )

# make a final "FINISHED!" file
finished_filepath = os.path.join(exp_folder, "finished.yaml")
printr("Save finished file", finished_filepath, flush=True)
if is_root_node():
    with open(finished_filepath, 'w') as fp:
        OmegaConf.save(config=cfg, f=fp.name)
printr("Done saving to finished_filepath", flush=True)

exp_name

# +
# if mymac and hi_indexable:
#     from src.driver.utils import make_Ustate
#     plt.figure(figsize=(20, 10))
#     Ustate_t_new = make_Ustate(te.target_state, op=te._proj_info[0], normalize=True)
#     Ustate_t_prev = te.target_state.to_array(normalize=True)
#     plt.scatter(np.arange(hid.n_states), te.state.to_array(normalize=True), alpha=1, label="vs", color='green')
#     plt.scatter(np.arange(hid.n_states), Ustate_t_new, alpha=0.4, label="target", marker='x', color='red')
#     plt.scatter(np.arange(hid.n_states), Ustate_t_prev, alpha=0.1, label="prev", color='grey', s=100)
#     plt.legend()
#     plt.show()

#     diff = te.state.to_array(normalize=True)-Ustate_t_new
#     idxs = np.argsort(np.abs(diff))[::-1][:10]
#     for idx in idxs:
#         lar = vs.hilbert.all_states()[idx,:]
#         for l in np.split(lar, 2, axis=-1):
#             print_mpi(l)
#         print_mpi(diff[idx])
#         print_mpi("-")
#     plt.scatter(np.arange(hid.n_states), diff, alpha=0.4, label="diff")
#     plt.legend()
#     plt.show()

#     plt.scatter(Ustate_t_new, diff, alpha=0.4, label="diff")
#     plt.scatter(te.state.to_array(normalize=True), diff, alpha=0.4, label="diff")
#     plt.legend()
#     plt.show()
# -


hid

# +
# timer_to_json(dyn_timer_obj, os.path.join(tevo_log_path, "timing_tevo.json"))
# print_mpi("TEVO timing:\n", dyn_timer_obj, flush=True)
# -

vs.n_parameters

# +
import json

if mymac:

    # first one is the mean field value
    Eref_0 = E_mf_beta.real
    plt.axhline(E_mf_beta.real, label=f"EMF0(b={beta0:.2f})", color='green')
    plt.axhline(Eref_0, label=f"E0(b={beta0:.2f})", color='red', linestyle='--')

    for b in [beta, beta_final]:
        if b is None:
            continue
        # Eref_0 = exact_finite_T_energy(ham_0.hamiltonian, args.beta).real
        Eref_t = exact_finite_T_energy(ham_t, b).real
        printr("Actual thermal energy:", Eref_t, "at beta = ", b)
        # print_mpi(Eref_0, Eref_t)
        # plt.axhline(Eref_0, label="E0(beta)")
        plt.axhline(Eref_t, label=f"Et(b={b:.2f})")
        plt.axvline(b/2)

    data_paths = [tevo_log_path]
    if beta_final is not None:
        data_paths.append(tevo_log_path2)
    
    for dpath, b in zip(data_paths, [beta, beta_final]):
        
        with open(f"{dpath}.log", 'r') as f:
            data = json.load(f)
        iters = data["ham_t"]["iters"]
        printr(iters)
        energy_0 = data["ham_0"]["Mean"]["real"]
        energy_t = data["ham_t"]["Mean"]["real"]
        mf_energy_0 = data["mf_ham0"]["Mean"]["real"]
    
        # print_mpi("Last Energy = ", energy[-1])
        # max_iter = np.max(iters)/2
    
        # plt.axhline(E_mf_beta.real, label="E0(beta)", color='red', linestyle='--')
        printr("Obtained energy", energy_t[-1], "at beta = ", )
        # plt.plot(iters, mf_energy_0, lw=3, color='blue', label="MFHam0(t), VMC")
        plt.plot(iters, energy_t, lw=3, color='black', label="HamT(t), VMC")
        plt.plot(iters, energy_0, lw=3, color='grey', label="Ham0(t), VMC", linestyle='--')
        
    
    plt.legend()
    plt.ylabel("Energy")
    plt.xlabel("time (imag)")
    plt.show()
# -

E_T

beta, V0, Vt

# +
# nk.exact.lanczos_ed(ham_0, k=4)

# +
# Ht = ham_t.to_dense()
# rho = scipy.linalg.expm(-beta*Ht)
# rho /= np.trace(rho)
# np.trace(rho @ Ht)
# -

te

if mymac and th_cfg.implicit:
    infid0 = data["inner_loss0"]["Mean"]["real"]
    infid1 = data["inner_loss0"]["Mean"]["real"]
    plt.plot(iters[1:], infid0)
    plt.plot(iters[1:], infid1)
    plt.show()


if mymac:
        # with open(os.path.join(outfolder, exp_name, "tevo.log"), 'r') as f:
    #     data = json.load(f)
    printr(data.keys())
    for k in ("last_scaled_error", "last_norm", "dt"):
        if k in data.keys():
            printr("KEY = ", k)
    #         if k == "last_scaled_error":
    #             plt.axhline(1, color='black')
            d = np.array(data[k]["value"])#[:500]
    #         print_mpi(d)
            time = np.array(data["t"]["value"])[:d.size]
            plt.plot(time, d)
            plt.yscale("log")
            plt.ylabel(k)
            plt.show()

vs.variables

# + active=""
#
# -




















































































































