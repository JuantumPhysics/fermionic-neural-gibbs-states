"""Opt-in first-work-factor prefactor reset for a loaded L4 diagnostic state."""
import flax.core
import math
import jax.numpy as jnp
import numpy as np


def validate_l4_initial_prefactor(enabled, lx, ly, spinless, implicit,
                                  exact_dynamics, fullsum, load_comp,
                                  separate_init, compress, previous_job_id,
                                  reuse_dthetadt, load_chpt=None,
                                  load_chpt2=None, force_restart=False,
                                  prefactor=0.05):
    if not enabled:
        return
    if (lx, ly) != (4, 4) or not spinless or not implicit or exact_dynamics or fullsum:
        raise ValueError('thermal.l4_initial_prefac_reset requires sampled spinless 4x4 implicit dynamics')
    if not math.isfinite(prefactor):
        raise ValueError('thermal.prefac_nmf must be finite for the L4 initial reset')
    if (not load_comp or separate_init or compress or previous_job_id is not None
            or reuse_dthetadt or load_chpt is not None or load_chpt2 is not None
            or force_restart):
        raise ValueError('thermal.l4_initial_prefac_reset requires a fresh load_comp run, '
                         'no restart options, sep_init=False, compress=False '
                         'and reuse_dthetadt=False')


def reset_first_work_prefactor(key, parameters, driver, *, value):
    """Set only prefac_nmf after QDynamics has copied its first target.

    The key is accepted for the standard noise-callback interface, but no
    random numbers are drawn. Later factors and later work steps are untouched.
    """
    del key
    if not (np.isclose(driver.t, 0.0) and driver._step_count == 0 and driver._proj_counter == 0):
        return parameters
    if 'prefac_nmf' not in parameters:
        raise ValueError('L4 initial prefactor reset requires a prefac_nmf parameter')
    result = flax.core.copy(parameters)
    result['prefac_nmf'] = jnp.full_like(result['prefac_nmf'], value)
    return result
