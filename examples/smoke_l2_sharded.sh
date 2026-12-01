#!/usr/bin/env bash
# Expose logical CPU devices before JAX initializes; a smoke test, not a benchmark.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [[ "${XLA_FLAGS:-}" != *--xla_force_host_platform_device_count* ]]; then
    export XLA_FLAGS="${XLA_FLAGS:-} --xla_force_host_platform_device_count=${FINITET_CPU_DEVICES:-2}"
fi
export JAX_PLATFORM_NAME=cpu
export NETKET_SHARDING=1
export FINITET_DISABLE_SHARDING=0
exec "$here/smoke_l2.sh" "$@"
