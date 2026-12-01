#!/usr/bin/env bash
# Available cases: 1a-beta025 and 1a-beta05.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python examples/figure_thermal.py --family 1a "$@"
