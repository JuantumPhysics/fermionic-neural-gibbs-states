#!/usr/bin/env bash
# Small 4×4 Hubbard example; arguments override defaults.
set -euo pipefail
cd "$(dirname "$0")/.."
# Override these variables for a validated sharded environment.
export FINITET_DISABLE_LOCAL_DIAGNOSTICS="${FINITET_DISABLE_LOCAL_DIAGNOSTICS:-1}"
export FINITET_DISABLE_SHARDING="${FINITET_DISABLE_SHARDING:-1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
exec python finiteT-main.py \
  Lx=4 Ly=4 spinless=False n_per_spin=7 \
  model.n_samples=1024 model.n_chains=1024 model.sweep_fac=1 model.n_discard=1 \
  model.chunk_size=16384 model.chunk_size_bwd=1024 \
  model.name=lastv3 model.optimized=True model.use_vit=True \
  model.n_layers=2 model.n_hidden_dim=24 model.n_heads=4 model.n_per_orb=24 \
  model.small_det=True model.n_det=1 model.use_bf=True model.use_j=True \
  model.new_jast=True model.use_edge_int=True model.use_site_exch=True \
  vmc.lr=0.02 vmc.ortho=False vmc.diag_shift=0.001 vmc.n_iters=1250 vmc.use_thf=True vmc.V0=0.0 \
  thermal.Vt=4.0 beta0=0.2 thermal.beta=0.2 thermal.beta_final=0.4 \
  thermal.dt=0.01 thermal.dt_Ic=null thermal.reuse_dthetadt=False \
  thermal.diag_shift=1e-6 thermal.clip=1e-9 thermal.lr=0.04 \
  thermal.n_iters=125 thermal.n_iters_first=1500 thermal.diag_prob=0.2 \
  thermal.sep_init=True thermal.sep_init_n_iters=30 thermal.imp_sampling=True \
  thermal.minsr_method=5 \
  thermal.n_samples_dump=0 thermal.momentum=0.95 thermal.target_infidelity=1e-9 \
  thermal.resample_y_every=5 thermal.prefac_nmf=0.05 thermal.verbose=2 "$@"
