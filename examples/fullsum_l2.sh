#!/usr/bin/env bash
# Small exact-summation wiring test on the 2x2 NetKet graph.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
case "${1:-spinful}" in
  spinful) if (($#)); then shift; fi; exec "$here/smoke_l2.sh" fullsum=True thermal.imp_sampling=False "$@" ;;
  spinless) shift; exec "$here/smoke_l2.sh" fullsum=True spinless=True n_per_spin=2 thermal.imp_sampling=False "$@" ;;
  *) echo "Usage: $0 [spinful|spinless] [key=value ...]" >&2; exit 2 ;;
esac
