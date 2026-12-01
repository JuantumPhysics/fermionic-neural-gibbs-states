from collections.abc import Callable
from functools import partial

from einops import rearrange

import jax
import jax.numpy as jnp
from netket import jax as nkjax
from netket.utils import timing
from netket.utils.types import Array


@partial(
    jax.jit,
    static_argnames=(
        "max_retries",
        "solver_fn",
    ),
)
def solve_until_not_nan(
    A, b,
    *,
    diag_shift: float | Array,
    solver_fn: Callable[[Array, Array], Array],
    factor_increase: float = 2.0,
    max_retries=8,
):    
    """
    Solve (A + reg*I) x = b with increasing reg until x has no NaNs/Infs.

    Args:
      A: [n, n] matrix
      b: [n] rhs
      reg0: initial regularization (scalar)
      reg_step: additive increase per retry (scalar)
      solver_fn: function (M, v) -> x  (e.g., lambda M, v: jnp.linalg.solve(M, v))
      max_retries: int, safety cap
    Returns:
      x, final_reg, num_retries, success
    """
    I = jnp.eye(A.shape[-1], dtype=A.dtype)

    def attempt(reg):
        out = solver_fn(A + reg * I, b)
        if isinstance(out, tuple):
            out, info = out
        else:
            info = {}
        return out, info
        
    reg0 = jnp.asarray(diag_shift, dtype=A.dtype)

    x0, info = attempt(reg0)
    init_state = (jnp.array(0, dtype=jnp.int64), reg0, x0, info)  # (i, reg, x)

    def cond_fun(state):
        i, reg, x, info = state
        any_nan = jnp.any(jnp.isnan(x))
        more = i < jnp.asarray(max_retries, dtype=jnp.int64)
        return jnp.logical_and(any_nan, more)

    def body_fun(state):
        i, reg, _, info = state
        new_reg = reg * factor_increase
        new_x, new_info = attempt(new_reg)
        return (i + 1, new_reg, new_x, new_info)

    i, final_reg, x, info = jax.lax.while_loop(cond_fun, body_fun, init_state)
    success = jnp.all(~jnp.isnan(x))
    
    info = {
        **info,
        "notnan" : success,
        "final_reg" : final_reg,
        "n_tries" : i,
    }
    return x, info
