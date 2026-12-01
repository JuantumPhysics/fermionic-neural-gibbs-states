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
if os.environ.get("SLURM_JOB_NUM_NODES", 1) == 1:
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
from fidelity.src.seed import state_seed_kwargs


@dataclass
class VMCConfig:
    V0: float | None = None # default is the same as Vt
    lr: float = 3e-2
    n_samples: int | None = None
    diag_shift: float = 1e-3
    n_iters: int = 1500
    momentum: float | None = None #0.9
    n_samples_obs: int | None = None
    diag_prob: float | None = None
    n_samples_dump: int | None = 0
    prefac_nmf: float = 1.0
    verbose: int = 1
    solver: str | None = None # None, 'svd', 'cholesky', 'lu', 'cg'
    
@dataclass
class ModelConfig:
    n_samples: int = 1024
    n_samples_dump: int | None = 0
    diag_prob: float | None = None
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

    cfg_nbk.previous_job_id = "login"
    
    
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
if model_cfg.name != 'lastv3' or not model_cfg.optimized:
    raise ValueError("The supported model is lastv3 with model.optimized=True")

Lx = cfg.Lx
Ly = cfg.Ly
V0 = vmc_cfg.V0
spinless = cfg.spinless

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

printr("V0 = ", V0)
if spinless:
    ham_0 = FermiHubbardJax(hi, g, t=1, U=None, V=V0)
else:
    ham_0 = FermiHubbardJax(hi, g, t=1, U=V0, V=None)

printr(hi)

# +
_N_str = "x".join([str(x) for x in hi.n_fermions_per_spin])
# cleaning up a bit for the strings

def make_exp_name(job_stamp, exp_name=None):
    if exp_name is None:
        hasspin = int(not spinless)
        exp_name = f"gs_L{Lx}x{Ly}_N{_N_str}_V{V0}_s{hasspin}"
        exp_name += f"_{job_stamp}"
    exp_folder = os.path.join(cfg.folder, "runs/groundstate", exp_name)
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



# always dump some samples when we're done
@partial(jax.jit, static_argnames=("apply_fun", "chunk_size"))
def chunk_evaluate(apply_fun, variables, x, chunk_size=None):
    x = x.reshape(-1, x.shape[-1])
    afun = partial(apply_fun, variables)
    return nk.jax.apply_chunked(afun, chunk_size=chunk_size)(x)

def dump_samples(folder, n_samples=model_cfg.n_samples_dump, save_params=True):
    from flax import serialization
    from netket.jax.sharding import extract_replicated
    if n_samples is None or n_samples == 0:
        return
    os.makedirs(folder, exist_ok=True)
    if hasattr(vs, "samples"): 
        printr("DUMP SAMPLES...", n_samples, flush=True)   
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
        filename = os.path.join(folder, f"samples.npz")
        printr("Dumping samples to file ", filename, flush=True)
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
        filename = os.path.join(folder, f"params.mpack")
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


# +
import netket.experimental as nkx
from src.models import Slater2ndOrtho
from src.models import Slater2ndNonOrtho
from fidelity.src.driver import VMC_SRt
from src.sampler import MetropolisFermionSpinExchange, MetropolisFermionSiteExchange

# + editable=true slideshow={"slide_type": ""}
# now run the optimization
# first step will take longer in order to compile
vmc_log_path = os.path.join(exp_folder, "vmc")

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
    # "ham_0" : ham_0,
}
if mymac:
    obs = {
        **obs,
        # "ham_0" : ham_0,
        # "mf_ham0" : mf_ham,
    }

if cfg.calc_hoppings:
    # move some expensive stuff here
    obs = {**obs, **hopping_correlations(hi, g, sz='ud'),}
    obs = {
        **obs,
        # "ham_0" : ham_0,
        # "ham_t" : ham_t,
        # "mf_ham0" : mf_ham,
    }

for k, o in obs.items():
    if hasattr(o, "_setup"):
        o._setup()
    mcs = o.max_conn_size
    if not isinstance(o, DiagonalOperator):
        printr(f"{k} has n_conn={mcs}", flush=True)
        printr(f"{k} has n_conn_samples={mcs*model_cfg.n_samples}", flush=True)
# -

# # Create the finite temperature orbitals


# # Finite temperature state

# +
import flax.linen as nn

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

from src.models.finiteT import TFDStateLastOptimizedV3

# %load_ext autoreload
# %autoreload 2
# -

minimal = True # always
olomorphic = False

hid = nk.hilbert.DoubledHilbert(hi)

if cfg.single_precision:
    param_dtype = jnp.float32
else:
    param_dtype = jnp.float64
printr("param_dtype = ", param_dtype, flush=True)

# print_mpi("pair_orbitals = ", pair_orbitals, flush=True)
# th_orbs_mat = jax.scipy.linalg.block_diag(*list(th_orbs))
key = jax.random.PRNGKey(0)
th_orbs_mat = jax.random.normal(key, (hi.size, hi.size), dtype=param_dtype)
assert th_orbs_mat.shape == (hi.size, hi.size)
assert not jnp.iscomplexobj(th_orbs_mat), "why would this happen?"
pair_matrix_init = matrix_to_init(th_orbs_mat)
pair_matrix_init_noise = matrix_to_init(th_orbs_mat, std=1e-2)

# +
# the default is if we're NOT compressing, so initializing to the MF model

model_name = str(model_cfg.name)
printr("Model name = ", model_name)
def make_thermal_model(
        use_bf=model_cfg.use_bf, 
        use_j=model_cfg.use_j, 
        pair_matrix_init=pair_matrix_init,
        # prefac_init=jax.nn.initializers.constant(-1),
        prefac_init=jax.nn.initializers.zeros,
        model_name=str(model_cfg.name)
    ):
    printr("Creating model with model_name = ", model_name)
    if model_name == 'lastv3':
        if not model_cfg.optimized:
            raise ValueError('lastv3 requires model.optimized=True')
        ma_fn = partial(TFDStateLastOptimizedV3, use_qk=model_cfg.use_qk, new_jast=model_cfg.new_jast)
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
        raise ValueError(f"Unknown model {model_name!r}; expected 'lastv3'")
    return ma

ma_kwargs = {}

ma_kwargs["pair_matrix_init"] = pair_matrix_init_noise
# ma_kwargs["prefac_init"] = jax.nn.initializers.zeros
    

ma = make_thermal_model(**ma_kwargs)
ma

# +
# sa = nk.sampler.MetropolisFermionHop(hi, graph=g, spin_symmetric=True)
# sa

# +
printr("="*100, flush=True)
holomorphic = False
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
    
    if model_cfg.diag_prob is not None:
        printr("Nonzero diag_prob = ", model_cfg.diag_prob, flush=True)
        assert 0 <= model_cfg.diag_prob <= 1
        rules = (
            rule, # must get full independent graph
            DiagonalExchangeRule(hid, physical_graph=sampler_graph), # needs doubled hilbert, but physical graph
            # DiagonalExchangeAnchoredRule(hid, physical_graph=sampler_graph, d_max=1, anchor_phys=True),
            # DiagonalExchangeAnchoredRule(hid, physical_graph=sampler_graph, d_max=1, anchor_phys=False),
            PASwapRule(),
        )
        swap_prob = 1e-2 # 1 %
        probabilities = (1-model_cfg.diag_prob-swap_prob, model_cfg.diag_prob, swap_prob)
        # probabilities = (1-model_cfg.diag_prob-swap_prob, model_cfg.diag_prob/2, model_cfg.diag_prob/2, swap_prob)
        
        rule = nk.sampler.rules.MultipleRules(rules, probabilities)
        
    sa = nk.sampler.MetropolisSampler(hid, rule, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hid.size*model_cfg.sweep_fac)))
else:
    
    if model_cfg.diag_prob is None:
        # FermionHop doesn't work for doubled space...
        # sa = nk.sampler.MetropolisFermionHop(hid, graph=doubled_graph, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hid.size*model_cfg.sweep_fac)))
        sa = nk.sampler.MetropolisExchange(hid, graph=doubled_graph, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hid.size*model_cfg.sweep_fac)))
    else:
        printr("Nonzero diag_prob = ", model_cfg.diag_prob, flush=True)
        assert 0 <= model_cfg.diag_prob <= 1
        rules = (
            nk.sampler.rules.ExchangeRule(graph=doubled_graph), # must get full independent graph
            DiagonalExchangeRule(hid, physical_graph=sampler_graph), # needs doubled hilbert, but physical graph
            # DiagonalExchangeAnchoredRule(hid, physical_graph=sampler_graph, d_max=1, anchor_phys=True),
            # DiagonalExchangeAnchoredRule(hid, physical_graph=sampler_graph, d_max=1, anchor_phys=False),
            PASwapRule(),
        )
        swap_prob = 1e-2 # 1 %
        probabilities = (1-model_cfg.diag_prob-swap_prob, model_cfg.diag_prob, swap_prob)
        # probabilities = (1-model_cfg.diag_prob-swap_prob, model_cfg.diag_prob/2, model_cfg.diag_prob/2, swap_prob)
        
        rule = nk.sampler.rules.MultipleRules(rules, probabilities)
        
        sa = nk.sampler.MetropolisSampler(hid, rule, n_chains=model_cfg.n_chains, sweep_size=int(np.ceil(hid.size*model_cfg.sweep_fac)))
if cfg.exact_mc:
    # just overwrite
    sa = nk.sampler.ExactSampler(hid)

printr("Sampler = ", sa)

# +
# ma = nk.models.LogStateVector(hi)
# vs0 = None
# if th_cfg.sep_init:
#     assert th_cfg.implicit, "only works with implicit"
#     if cfg.fullsum:
#         vs0 = nk.vqs.FullSumState(hid, ma0)
#     else:
#         vs0 = nk.vqs.MCState(sa, ma0, n_discard_per_chain=model_cfg.n_discard, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size)
#     vs0 = initialize_diagonal_samples(vs0)
#         # vs = nk.vqs.MCMixedState(sa, ma, n_discard_per_chain=args.n_discard_per_chain, n_samples=args.n_samples, chunk_size=args.chunk_size)
#         # if vs.chunk_size is None:.
#         #     vs.chunk_size = vs.n_samples // nkjax.device_count()()
#     if hasattr(vs0, "samples"):
#         printr("RUNNING v0 THERMAL STATE HOT!", flush=True)
#         for _ in range(10):
#             vs0.samples
#             vs0.reset()
#         if hasattr(vs0.sampler_state, "acceptance"):
#             printr("Acceptance v0 = ", vs0.sampler_state.acceptance, flush=True)
        
# vs_is = None
# if th_cfg.imp_sampling and not cfg.fullsum:
#     assert th_cfg.implicit, "only works with implicit"
#     sa_is = sa.replace(machine_pow=th_cfg.imp_sampling_pow) # let's just take another factor
#     vs_is = nk.vqs.MCState(sa_is, ma, n_discard_per_chain=model_cfg.n_discard, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size)
#     vs_is = initialize_diagonal_samples(vs_is)
#     # vs = nk.vqs.MCMixedState(sa, ma, n_discard_per_chain=args.n_discard_per_chain, n_samples=args.n_samples, chunk_size=args.chunk_size)
#     # if vs.chunk_size is None:.
#     #     vs.chunk_size = vs.n_samples // nkjax.device_count()()
#     if hasattr(vs_is, "samples"):
#         printr("RUNNING vs_is THERMAL STATE HOT!", flush=True)
#         for _ in range(10):
#             vs_is.samples
#             vs_is.reset()
#         if hasattr(vs_is.sampler_state, "acceptance"):
#             printr("Acceptance = ", vs_is.sampler_state.acceptance, flush=True)
    

if cfg.fullsum:
    vs = nk.vqs.FullSumState(hid, ma, **state_seed_kwargs(cfg.seed, "groundstate-main", sampled=False))
else:
    vs = nk.vqs.MCState(sa, ma, n_discard_per_chain=model_cfg.n_discard, n_samples=model_cfg.n_samples, chunk_size=model_cfg.chunk_size, **state_seed_kwargs(cfg.seed, "groundstate-main", sampled=True))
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


# Setup ground state optimization in the doubled space
printr("Setting up Ground State optimization in doubled space...", flush=True)

# Create doubled operator from physical hamiltonian
# We use ham_t as the target Hamiltonian for the ground state
from src.operator import ThermofieldDoubledOperatorJax
target_op = ThermofieldDoubledOperatorJax(op=ham_0)

import optax
n_iters = vmc_cfg.n_iters
div_factor = 100
lr_schedule = optax.schedules.cosine_onecycle_schedule(n_iters, vmc_cfg.lr, pct_start=0.5, div_factor=div_factor, final_div_factor=10/div_factor)

opt = nk.optimizer.Sgd(learning_rate=lr_schedule)

from fidelity.src.driver import VMC_SRt

printr("Number of parameters = ", vs.n_parameters, flush=True)
if hasattr(vs, "n_samples"):
    printr("Number of samples = ", vs.n_samples, flush=True)

if vmc_cfg.solver is None or vmc_cfg.solver == 'svd':
    linear_solver_fn = netket.optimizer.solver.svd
elif vmc_cfg.solver == 'cholesky':
    linear_solver_fn = netket.optimizer.solver.cholesky
elif vmc_cfg.solver == 'lu' or vmc_cfg.solver == 'solve':
    linear_solver_fn = netket.optimizer.solver.solve
elif vmc_cfg.solver == 'cg':
    linear_solver_fn = jax.scipy.sparse.linalg.cg
else:
    raise ValueError("Unknown solver: ", vmc_cfg.solver)
printr("Solver string = ", vmc_cfg.solver, flush=True)
printr("Solver = ", linear_solver_fn, flush=True)

# if hasattr(vs, "samples") and vs.n_parameters >= vs.n_samples:
if hasattr(vs, "samples"):
    printr("Using minSR for doubled-space VMC", flush=True)
    gs_doubled = VMC_SRt(
        target_op,
        opt,
        diag_shift=vmc_cfg.diag_shift,
        variational_state=vs,
        use_ntk=True,
        # on_the_fly=True,
        chunk_size_bwd=model_cfg.chunk_size_bwd,
        momentum=vmc_cfg.momentum,
        linear_solver_fn=linear_solver_fn,
    )     
else:
    printr("Using SR for doubled-space VMC", flush=True)
    qgt = nk.optimizer.qgt.QGTJacobianDense
    sr = nk.optimizer.SR(qgt, diag_shift=vmc_cfg.diag_shift, holomorphic=False)
    gs_doubled = nk.driver.VMC(target_op, opt, variational_state=vs, preconditioner=sr)

printr("VMC driver in doubled space = ", gs_doubled, flush=True)

gs_log_path = os.path.join(exp_folder, "gs_doubled")

def _time_callback(step, log_data, driver):
    log_data["current_time"] = str(datetime.now())
    return True

# def dump_samples_cb(step, log_data, driver):
#     if step == vmc_cfg.n_iters -1:
#         dump_samples(exp_folder, save_params=False)
#     return True

from fidelity.src.logging import FidelityJsonLog
json_log = FidelityJsonLog(gs_log_path, save_params_every=100, verbose=False, autoflush_cost=0)

printr("Start running Ground State VMC in doubled space...", flush=True)
with nk.utils.timing.Timer() as timer_obj:
    gs_doubled.run(n_iters, out=json_log, callback=[_time_callback])
printr("Done running Ground State VMC in doubled space", flush=True)
printr("Result = ", gs_doubled._loss_stats, flush=True)
dump_samples(exp_folder, save_params=False)

# make a final "FINISHED!" file
finished_filepath = os.path.join(exp_folder, "finished.yaml")
printr("Save finished file", finished_filepath, flush=True)
with open(finished_filepath, 'w') as fp:
    if is_root_node():
        OmegaConf.save(config=cfg, f=fp.name)
printr("Done saving to finished_filepath", flush=True)

printr("Timing:\n", timer_obj, flush=True)
