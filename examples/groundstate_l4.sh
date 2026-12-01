#!/usr/bin/env bash
# 4×4 ground-state example; arguments override the values below.
set -euo pipefail
cd "$(dirname "$0")/.."
# Override these variables for a validated sharded environment.
export FINITET_DISABLE_LOCAL_DIAGNOSTICS="${FINITET_DISABLE_LOCAL_DIAGNOSTICS:-1}"
export FINITET_DISABLE_SHARDING="${FINITET_DISABLE_SHARDING:-1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
exec python groundstate-main.py Lx=4 Ly=4 n_per_spin=7 \
  model.n_samples=1024 model.n_chains=1024 model.sweep_fac=1 model.n_discard=4 \
  model.chunk_size=16384 model.chunk_size_bwd=1024 model.n_layers=2 \
  model.n_hidden_dim=24 model.n_heads=6 model.n_per_orb=24 \
  model.name=lastv3 model.optimized=True model.use_vit=True model.small_det=True \
  model.new_jast=True model.use_bf=True model.use_j=True model.n_det=1 \
  model.use_site_exch=True model.diag_prob=0.1 vmc.V0=6.5 vmc.lr=0.01 \
  vmc.diag_shift=0.001 vmc.n_iters=2500 vmc.n_samples_dump=32768 \
  vmc.momentum=0.95 vmc.solver=lu vmc.prefac_nmf=0.05 vmc.verbose=2 "$@"
