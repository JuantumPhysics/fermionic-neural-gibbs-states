#!/usr/bin/env bash
# Cases 2a-u2-n26, 2a-u2-n28, 2a-u4-n26, 2a-u6p5-n26; dry-run by default.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python examples/figure_thermal.py --family 2a "$@"
