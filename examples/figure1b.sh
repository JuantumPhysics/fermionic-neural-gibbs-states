#!/usr/bin/env bash
# 4x4 spinless t–V model, N=7, V=6.5.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python examples/figure_thermal.py --family 1b "$@"
