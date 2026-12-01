"""Probability validation for the doubled Metropolis proposal mixture."""
import math

PA_SWAP_PROBABILITY = 0.01


def validate_pa_swap_scope(swap_probability, spinless, lx, ly, diagonal_probability):
    """Limit this diagnostic override to the requested spinless L4 system."""
    if swap_probability != PA_SWAP_PROBABILITY and (
        not spinless or lx != 4 or ly != 4 or diagonal_probability is None
    ):
        raise ValueError('nondefault thermal.pa_swap_prob requires spinless L=4x4 and thermal.diag_prob')
    if diagonal_probability is not None:
        doubled_exchange_probabilities(diagonal_probability, swap_probability)


def doubled_exchange_probabilities(diagonal_probability, swap_probability=PA_SWAP_PROBABILITY):
    """Return (site, diagonal, swap) probabilities, requiring a valid mixture."""
    swap = swap_probability
    if not math.isfinite(swap) or not 0 <= swap <= 1:
        raise ValueError('thermal.pa_swap_prob must be finite and between 0 and 1 inclusive')
    if not math.isfinite(diagonal_probability) or not 0 <= diagonal_probability <= 1 - swap:
        raise ValueError(
            f'thermal.diag_prob must be between 0 and {1-swap:g} inclusive; '
            f'the physical/auxiliary swap reserves probability {swap:g}'
        )
    return (1 - diagonal_probability - swap, diagonal_probability, swap)
