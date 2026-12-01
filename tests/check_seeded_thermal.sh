#!/usr/bin/env bash
# End-to-end CPU regression; pass a fresh, empty output directory.
set -euo pipefail
cd "$(dirname "$0")/.."
output="${1:?Usage: tests/check_seeded_thermal.sh EMPTY_OUTPUT_DIRECTORY}"
if [[ -e "$output" ]] && [[ -n "$(ls -A "$output")" ]]; then
  echo "Output directory must be empty: $output" >&2
  exit 2
fi
mkdir -p "$output"
output="$(cd "$output" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" MPLBACKEND=Agg
args=(folder="$output" seed=123 model.n_layers=1 model.n_hidden_dim=4 model.n_heads=2 model.n_per_orb=4)
for label in single_a single_b; do
  echo "Running $label"
  NETKET_SHARDING=0 FINITET_DISABLE_SHARDING=1 XLA_FLAGS=--xla_force_host_platform_device_count=1 \
    ./examples/smoke_l2.sh "${args[@]}" exp_name="$label" > "$output/$label.stdout" 2>&1
done
echo 'Running sharded'
XLA_FLAGS=--xla_force_host_platform_device_count=2 ./examples/smoke_l2_sharded.sh \
  "${args[@]}" exp_name=sharded > "$output/sharded.stdout" 2>&1
python tests/compare_seeded_runs.py "$output/runs/thermal/single_a" "$output/runs/thermal/single_b"
python tests/compare_seeded_runs.py "$output/runs/thermal/single_a" "$output/runs/thermal/sharded"
