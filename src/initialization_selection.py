"""Optional selection of a stored initialization parameter snapshot."""
import numpy as np


def restore_best_initialization(state, variables):
    """Restore tracked variables and clear the cached samples for re-evaluation."""
    if variables is None:
        raise ValueError("No initialization checkpoint was observed; cannot restore best")
    state.variables = variables
    state.reset()


def restore_last_accepted_initialization(state, driver):
    """Discard an unevaluated final proposal and restore the last checkpoint.

    Acceptance uses the driver's existing stochastic criterion, so this is not
    a guarantee of a good fit. Never infer accuracy from a noisy loss alone.
    """
    checkpoint = driver._checkpoint
    if checkpoint is None or not np.isfinite(checkpoint.loss_stats.mean):
        raise ValueError('No finite accepted initialization checkpoint is available')
    state.variables = checkpoint.variables
    state.reset()


def select_initialization_optimizer(choice, legacy_optimizer, scheduled_optimizer):
    """Choose the optimizer actually passed to separate initial compression."""
    if choice == 'legacy':
        return legacy_optimizer
    if choice == 'scheduled_sgd':
        return scheduled_optimizer
    raise ValueError('thermal.sep_init_optimizer must be legacy or scheduled_sgd')
