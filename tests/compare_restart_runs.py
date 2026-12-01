"""Compare controlled uninterrupted and resumed runs, including duplicate boundaries.

Usage: python tests/compare_restart_runs.py CONTINUOUS_RUN RESUMED_RUN
Energy means (real and imaginary), variances, standard errors, and final
parameters are checked. Duplicate timestamps are reported; every duplicate
value must agree within numerical tolerance. This does not check every log
field, convergence, historical seeds, or multi-host behavior.
"""
import json
import sys
from pathlib import Path

import flax.serialization
import jax
import numpy as np


def deduplicate(data, label):
    times = np.asarray(data["iters"], dtype=float)
    values = np.asarray(data["value"], dtype=float)
    if times.shape != values.shape or times.ndim != 1 or not len(times):
        raise AssertionError(f"{label}: malformed or empty observable log")
    result_t = []
    result_v = []
    for t, v in zip(times, values):
        if result_t and np.isclose(t, result_t[-1], rtol=0, atol=1e-12):
            np.testing.assert_allclose(v, result_v[-1], rtol=1e-9, atol=1e-10,
                                       err_msg=f"{label}: duplicate timestamp {t} has a different value")
            print(f"{label}: duplicate boundary timestamp {t:g}")
        else:
            if result_t and t < result_t[-1]:
                raise AssertionError(f"{label}: timestamps are not increasing")
            result_t.append(t)
            result_v.append(v)
    return np.asarray(result_t), np.asarray(result_v)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    left, right = map(Path, sys.argv[1:])
    for filename in ("tevo.log", "tevo_part2.log"):
        a = json.loads((left / filename).read_text())["ham_t"]
        b = json.loads((right / filename).read_text())["ham_t"]
        for field, component in (("Mean", "real"), ("Mean", "imag"),
                                 ("Variance", None), ("Sigma", None)):
            x, y = a[field], b[field]
            if component is not None:
                x, y = x[component], y[component]
            ta, va = deduplicate(x, f"continuous {filename} {field} {component or ''}")
            tb, vb = deduplicate(y, f"resumed {filename} {field} {component or ''}")
            np.testing.assert_allclose(ta, tb, rtol=0, atol=1e-12)
            np.testing.assert_allclose(va, vb, rtol=1e-9, atol=1e-10)
            print(f"{filename} {field} {component or ''}: max diff {np.max(np.abs(va-vb)):.3g}")
    a = flax.serialization.msgpack_restore((left / "tevo_part2.mpack").read_bytes())
    b = flax.serialization.msgpack_restore((right / "tevo_part2.mpack").read_bytes())
    la, sa = jax.tree_util.tree_flatten(a)
    lb, sb = jax.tree_util.tree_flatten(b)
    if sa != sb:
        raise AssertionError("Parameter tree structures differ")
    diffs = []
    for x, y in zip(la, lb):
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-10)
        if np.size(x):
            diffs.append(np.max(np.abs(x-y)))
    print(f"Final parameters: max diff {max(diffs):.3g}")


if __name__ == "__main__":
    main()
