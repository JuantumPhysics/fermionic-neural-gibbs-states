"""Explicit work-stage scheduling choice for spinless 4×4 diagnostics."""
import numpy as np
import optax


def validate_l4_schedule(enabled, lx, ly, spinless, implicit, exact_dynamics):
    if enabled and (lx != 4 or ly != 4 or not spinless or not implicit or exact_dynamics):
        raise ValueError('thermal.l4_constant_schedule requires spinless 4x4 implicit variational dynamics')


def validate_l4_sampling_controls(long_chain, rollback_warmups, lx, ly, spinless,
                                  implicit, exact_dynamics, fullsum, importance,
                                  imp_y_psi, blur, historical_warmup):
    """Limit sampling controls to the supported L4 route."""
    if rollback_warmups is not None and (isinstance(rollback_warmups, bool)
            or not isinstance(rollback_warmups, int) or rollback_warmups < 1):
        raise ValueError('thermal.l4_rollback_warmups must be a positive integer or null')
    if not long_chain and rollback_warmups is None:
        return
    if ((lx, ly) != (4, 4) or not spinless or not implicit or exact_dynamics
            or fullsum or importance or imp_y_psi or blur is not None):
        raise ValueError('L4 sampling controls require sampled spinless 4x4 '
                         'implicit dynamics without importance or blur')
    if long_chain and not historical_warmup:
        raise ValueError('thermal.l4_long_chain_warmup requires thermal.l4_historical_warmup=True')


def validate_l4_second_iterations(count, lx, ly, spinless, implicit, exact_dynamics,
                                  compress, tre_order):
    """Validate the first-step factor-1 iteration budget."""
    if count is None:
        return
    if (isinstance(count, bool) or not isinstance(count, int) or count < 1):
        raise ValueError('thermal.l4_first_step_second_iters must be a positive integer')
    if ((lx, ly) != (4, 4) or not spinless or not implicit or exact_dynamics
            or compress or tre_order != 2):
        raise ValueError('thermal.l4_first_step_second_iters requires spinless 4x4 '
                         'implicit work without compression and Taylor order 2')


def work_learning_rate(enabled, lr, n_iter, t, projection_count, fig1a_schedule=False):
    """Keep inherited schedule by default; opt in to constant work LR."""
    if not enabled and np.isclose(t, 0) and projection_count == 0:
        return optax.schedules.cosine_onecycle_schedule(
            n_iter, lr/4, pct_start=0.5, div_factor=10, final_div_factor=1/10)
    if fig1a_schedule and not enabled:
        return optax.schedules.cosine_onecycle_schedule(
            n_iter, lr, pct_start=0.8, div_factor=1, final_div_factor=10)
    return lr


def selected_shift(enabled, is_work_stage, configured_shift, inherited_schedule,
                   historical_cooling=False):
    """Apply opt-in stage-specific shifts; defaults leave cooling unchanged."""
    if (enabled and is_work_stage) or (historical_cooling and not is_work_stage):
        return configured_shift
    return inherited_schedule


def later_projection_iterations(enabled, t, n_iters, is_work_stage=True):
    """The recorded L4 run uses its nominal budget after t=0, including cooling."""
    return n_iters if enabled and (not is_work_stage or not np.isclose(t, 0)) else None


def l4_warmup_cycles(t, projection_count, compressed=False):
    """Work-stage warmup; cycles are not sampler sweeps."""
    return 10 if not compressed and np.isclose(t, 0) and projection_count == 0 else 4


def fig1a_projection_iterations(t, step_count, n_iters):
    """Return the recorded schedule away from the initial work projection."""
    if np.isclose(t, 0):
        return None
    return int(n_iters * 3) if step_count == 0 else n_iters


def fig1c_learning_rate(lr, n_iter, t, projection_count, first_pct):
    """Recorded L4 Hubbard work-stage one-cycle schedule."""
    if np.isclose(t, 0) and projection_count == 0:
        return optax.schedules.cosine_onecycle_schedule(
            n_iter, lr, pct_start=first_pct, div_factor=10, final_div_factor=0.1)
    return optax.schedules.cosine_onecycle_schedule(
        n_iter, lr, pct_start=0.8, div_factor=1, final_div_factor=10)


def fig1c_diagonal_shift(beta, n_iters, first_step, coupling, end_value):
    """Recorded importance-sampled L4 Hubbard diagonal-shift schedule."""
    start = 1e-2
    scale = np.sqrt(max(min(abs(coupling), 4.0), 0.1))
    if first_step:
        start, begin, end = 1e-1, .1, .3
    elif beta < 1 / scale:
        begin, end = .1, .2
    elif beta < 2 / scale:
        begin, end = .3, .5
    else:
        end_value = max(end_value, 1e-4)
        begin, end = .3, .5
    first = int(np.rint(begin * n_iters))
    last = int(np.rint(end * n_iters))
    return optax.schedules.exponential_decay(
        start, last - first, end_value / start,
        transition_begin=first, end_value=end_value)
