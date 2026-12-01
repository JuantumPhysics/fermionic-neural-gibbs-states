#!/usr/bin/env bash
# Tiny CPU wiring test, not a converged calculation or a physics benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
export FINITET_DISABLE_LOCAL_DIAGNOSTICS=1
export FINITET_DISABLE_SHARDING="${FINITET_DISABLE_SHARDING:-1}"
export MPLBACKEND=Agg
exec python finiteT-main.py \
  Lx=2 Ly=2 n_per_spin=1 \
  model.n_samples=1024 model.n_chains=32 model.chunk_size=32 model.chunk_size_bwd=32 \
  model.n_layers=2 model.n_hidden_dim=8 model.n_heads=2 model.n_per_orb=8 \
  model.name=lastv3 model.small_det=True model.n_det=1 model.use_bf=True model.use_j=True \
  model.new_jast=True model.use_edge_int=True model.use_site_exch=True \
  vmc.use_thf=True vmc.V0=0 vmc.n_iters=2 \
  thermal.Vt=1 thermal.beta=0.02 beta0=0.02 thermal.beta_final=0.04 thermal.dt=0.01 \
  thermal.n_iters=2 thermal.n_iters_first=2 thermal.sep_init=True thermal.sep_init_n_iters=2 \
  thermal.minsr_method=5 \
  thermal.reuse_dthetadt=False thermal.dt_Ic=null thermal.n_samples_dump=0 "$@"
