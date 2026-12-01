#!/usr/bin/env bash
# Small controlled restart test; supply a fresh, empty output directory.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:?Usage: tests/check_importance_restart.sh EMPTY_OUTPUT_DIRECTORY}"
if [[ -e "$output" ]] && [[ -n "$(ls -A "$output")" ]]; then
  echo "Output directory must be empty: $output" >&2
  exit 2
fi
mkdir -p "$output"
output="$(cd "$output" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" MPLBACKEND=Agg
args=(folder="$output" seed=123 model.n_layers=1 model.n_hidden_dim=4 model.n_heads=2
      model.n_per_orb=4 thermal.imp_sampling=True)
for stage in continuous first; do
  if [[ "$stage" == continuous ]]; then beta=0.04; else beta=0.03; fi
  echo "Running $stage"
  JOB_NAME="$stage" ./examples/smoke_l2_sharded.sh "${args[@]}" thermal.beta_final="$beta" > "$output/$stage.stdout" 2>&1
done
first="$output/runs/thermal/tf_L2x2_N1x1_V0.0x1.0_s1_first"
# Simulate an interrupted job, only in the new directory generated above.
test -f "$first/finished.yaml"
rm "$first/finished.yaml"
echo 'Running continuation'
JOB_NAME=second ./examples/smoke_l2_sharded.sh "${args[@]}" thermal.beta_final=0.04 previous_job_id=first > "$output/second.stdout" 2>&1
python tests/compare_restart_runs.py \
  "$output/runs/thermal/tf_L2x2_N1x1_V0.0x1.0_s1_continuous" \
  "$output/runs/thermal/tf_L2x2_N1x1_V0.0x1.0_s1_second"
