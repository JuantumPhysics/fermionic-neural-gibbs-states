"""Diagnostics for normalized or unnormalized importance weights.

The returned ESS quantifies weight concentration only; it does not account
for autocorrelation or uncertainty in the other fidelity sample set.
"""
import jax.numpy as jnp
from netket.utils import mpi
from ..utils import mpi_logsumexp_jax


def weight_ess(log_weights):
    """Global inverse concentration: (sum w)**2 / sum(w**2).

    Input represents real, nonnegative weights. The existing global log-sum
    helper uses a complex-safe logarithm, so even valid real input can yield a
    complex result with zero imaginary part; emit a real-valued diagnostic.
    """
    return jnp.real(jnp.exp(2 * mpi_logsumexp_jax(log_weights) - mpi_logsumexp_jax(2 * log_weights)))


def weight_diagnostics(aux):
    """Summarize already-computed weights, preferring post-clipping values."""
    out = {}
    for side in ('x', 'y'):
        raw = aux.get(f'log_w_{side}_corr')
        if raw is None:
            raw = aux.get(f'log_w_{side}')
        if raw is not None:
            out[f'weight_ess_{side}'] = weight_ess(raw)
        clipped = aux.get(f'n_clipped_{side}')
        if clipped is not None:
            # The estimator records a process-local count under legacy MPI;
            # JAX-sharded sums already cover the global device array.
            out[f'n_clipped_{side}'] = mpi.mpi_sum_jax(clipped)[0]
    return out
