#!/usr/bin/env bash
# Cases 1c-u1, 1c-u2, 1c-u4. Run --help for required choices; dry-run by default.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python examples/figure_thermal.py --family 1c "$@"
