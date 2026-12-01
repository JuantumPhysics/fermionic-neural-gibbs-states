"""Iteration counts for the projections at the start of evolution."""


def initial_projection_iterations(n_iters, n_iters_first, proj_count, second_first_iterations=None):
    """Return the requested iteration count for a projection at t=0."""
    if proj_count == 0:
        return int(n_iters * 20) if n_iters_first is None else n_iters_first
    if proj_count == 1 and second_first_iterations is not None:
        return second_first_iterations
    limit = int(n_iters * 10)
    return limit if n_iters_first is None else min(limit, n_iters_first)
