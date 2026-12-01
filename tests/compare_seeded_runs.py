"""Compare output fields from two controlled runs.

Usage: python tests/compare_seeded_runs.py RUN_A RUN_B
This checks the energy statistics and saved final parameters, not every log field.
"""
import json
import sys
from pathlib import Path

import flax.serialization
import jax
import numpy as np

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
left, right = map(Path, sys.argv[1:])
for filename in ("tevo.log", "tevo_part2.log"):
    a = json.loads((left / filename).read_text())["ham_t"]
    b = json.loads((right / filename).read_text())["ham_t"]
    for field, component in (("Mean", "real"), ("Mean", "imag"), ("Variance", None), ("Sigma", None)):
        x, y = a[field], b[field]
        if component is not None:
            x, y = x[component], y[component]
        np.testing.assert_array_equal(x["iters"], y["iters"])
        x, y = np.asarray(x["value"]), np.asarray(y["value"])
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-10)
        print(f"{filename} {field} {component or ''}: max difference {np.max(np.abs(x-y)):.3g}")
    print(f"{filename} TauCorrMax (may be undefined):", a["TauCorrMax"]["value"], b["TauCorrMax"]["value"])
a = flax.serialization.msgpack_restore((left / "tevo_part2.mpack").read_bytes())
b = flax.serialization.msgpack_restore((right / "tevo_part2.mpack").read_bytes())
leaves_a, structure_a = jax.tree_util.tree_flatten(a)
leaves_b, structure_b = jax.tree_util.tree_flatten(b)
if structure_a != structure_b:
    raise AssertionError("Parameter tree structures differ")
diffs = []
for x, y in zip(leaves_a, leaves_b):
    np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-10)
    if np.size(x):
        diffs.append(np.max(np.abs(x-y)))
print(f"Final parameters: max difference {max(diffs):.3g}")
