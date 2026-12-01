"""Diagnostic two-sample uncertainty for an unmodified fidelity estimate.

This is NOT used for optimizer decisions. The caller supplies chain-by-time
local overlap ratios and unnormalized nonnegative weights. It estimates the
uncertainty of Re(mean_x(f) * mean_y(g)) using first-order self-normalized
influence functions and nonoverlapping within-chain batch means. It assumes
independent x/y sample sets, stationary chains and fixed clipping masks; it
does not implement control variates, adaptive clipping or target reuse.
"""
import numpy as np


def _side(local, weights):
    local = np.asarray(local)
    weights = np.asarray(weights, dtype=float)
    if local.ndim != 2 or weights.shape != local.shape:
        raise ValueError('local ratios and weights must be equal-shaped (chains, steps)')
    if not np.all(np.isfinite(local)) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('ratios and nonnegative weights must be finite')
    total = weights.sum()
    if total <= 0:
        raise ValueError('at least one sample must have positive weight')
    normalized = weights / total
    return local, normalized, np.sum(normalized * local)


def _batch_mean_variance(values, block_size):
    nchains, nsteps = values.shape
    if block_size < 1 or nsteps % block_size:
        raise ValueError('block size must divide the number of steps per chain')
    batches = values.reshape(nchains, nsteps//block_size, block_size).mean(axis=-1).ravel()
    if batches.size < 2:
        raise ValueError('at least two batches are required')
    return np.var(batches, ddof=1) / batches.size


def two_sample_fidelity_uncertainty(f_x, w_x, f_y, w_y, *, block_x=1, block_y=1):
    """Return fidelity and first-order uncertainty from x and y separately.

    For real target loss I=1-Re(F), error is the same as Re(F). For complex
    ratios this uses real-valued influence functions, not complex variances.
    Zero weights represent masks fixed independently of the observed samples.
    """
    x, wx, mx = _side(f_x, w_x)
    y, wy, my = _side(f_y, w_y)
    ix = np.real(x.size * wx * (x - mx) * my)
    iy = np.real(y.size * wy * (y - my) * mx)
    vx, vy = _batch_mean_variance(ix, block_x), _batch_mean_variance(iy, block_y)
    return {'infidelity': float(1-np.real(mx*my)),
            'error_x': float(np.sqrt(vx)), 'error_y': float(np.sqrt(vy)),
            'error_combined': float(np.sqrt(vx+vy)),
            'weight_ess_x': float(1/np.sum(wx**2)),
            'weight_ess_y': float(1/np.sum(wy**2)),
            'batches_x': int(x.size//block_x), 'batches_y': int(y.size//block_y)}
