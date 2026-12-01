"""Bootstrap estimator shared by the QuSpin reference and its CPU test."""
import numpy as np


def bootstrap_mean(O_r, Z_r, n_bootstrap=500, rng=None):
    """Return the ratio of means and bootstrap error over random vectors."""
    O_r = np.asarray(O_r)
    Z_r = np.asarray(Z_r)
    rng = np.random.default_rng() if rng is None else rng
    avg = np.nanmean(O_r, axis=0) / np.nanmean(Z_r, axis=0)
    R = O_r.shape[0]
    acc = np.zeros_like(avg)
    for _ in range(n_bootstrap):
        sel = rng.integers(0, R, size=R)
        boot = np.nanmean(O_r[sel, ...], axis=0) / np.nanmean(Z_r[sel, ...], axis=0)
        acc += (boot - avg) ** 2
    return avg, np.sqrt(acc / n_bootstrap)
