"""Exercise exact-state repeated rejection without changing optimizer behavior.

Run from the package root: python tests/check_fullsum_backtracking.py
The large step is intentionally chosen to force a rollback loop.
"""
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault('NETKET_SHARDING', '0')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax

from fidelity.src.driver.fidelity import InfidelityOptimizer

hilbert = nk.hilbert.Qubit(2)
model = nk.models.LogStateVector(hilbert, param_dtype=jnp.float64)
psi = nk.vqs.FullSumState(hilbert, model, seed=1)
phi = nk.vqs.FullSumState(hilbert, model, seed=2)
initial = np.array([0.2, -0.4, 0.1, 0.6])
psi.parameters = {'logstate': jnp.asarray(initial)}
phi.parameters = {'logstate': jnp.array([-0.3, 0.5, -0.2, 0.1])}
optimizer = InfidelityOptimizer(phi, optax.sgd(100), variational_state=psi,
                                n_sigma_check=1.01, n_redo=5)
seen = []
def track(step, log, driver):
    seen.append((float(log['Infidelity'].mean.real), driver._do_backtrack))
    return True

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    optimizer.run(10, callback=track, show_progress=False)

# Fixed reference numbers and final state are from the same toy optimizer before
# adding the warning. Checking them makes the warning-only change observable.
np.testing.assert_allclose([item[0] for item in seen],
    [0.2736554617917092, 0.4730803178049837] * 5, atol=1e-12, rtol=1e-12)
assert [item[1] for item in seen] == [False, True] * 5
np.testing.assert_allclose(psi.parameters['logstate'], initial, atol=1e-12)
stalled = [w for w in caught if 'repeatedly reported the same rejected and reference losses' in str(w.message)]
assert len(stalled) == 1, [str(w.message) for w in caught]
print('Exact backtracking stall warning raised once; reference trajectory unchanged')
