import jax
import jax.numpy as jnp
from jax import tree_util as jtu
import optax

# ---------------- WeightNorm (axis=-1, only for ndim>=2) ----------------

def _is_wnorm_leaf(x):
    return isinstance(x, dict) and ("g" in x) and ("v" in x)

def _decompose_last_axis(arr: jnp.ndarray, eps: float = 1e-8, gmin: float | None = None):
    # Only apply to arrays of rank >= 2 (kernels)
    if not isinstance(arr, jnp.ndarray) or arr.ndim < 2:
        return arr
    # norm over all axes except the last
    red_axes = tuple(range(arr.ndim - 1))
    v_norm = jnp.linalg.norm(arr, axis=red_axes, keepdims=True)        # shape (1,..,1,out)
    g = jnp.squeeze(v_norm, axis=red_axes)                              # shape (out,)
    if gmin is not None:
        g = jnp.maximum(g, jnp.asarray(gmin, dtype=arr.dtype))
    v = arr / jnp.maximum(v_norm, eps)                                  # unit-norm along red_axes
    return {"g": g, "v": v}

def _recompose_last_axis(leaf, eps: float = 1e-8):
    # Turn {"g","v"} back into an array via w = g * v / ||v||
    if not _is_wnorm_leaf(leaf):
        return leaf
    v, g = leaf["v"], leaf["g"]
    red_axes = tuple(range(v.ndim - 1))
    v_norm = jnp.linalg.norm(v, axis=red_axes, keepdims=True)
    v_unit = v / jnp.maximum(v_norm, eps)
    g_b = jnp.reshape(g, (1,) * (v.ndim - 1) + (v.shape[-1],))
    return v_unit * g_b

def decompose_tree_last_axis(params, eps: float = 1e-8, gmin: float | None = None):
    return jtu.tree_map(lambda x: _decompose_last_axis(x, eps=eps, gmin=gmin), params)

def recompose_tree_last_axis(params, eps: float = 1e-8):
    # is_leaf is needed so dict leaves aren’t traversed
    return jtu.tree_map(lambda x: _recompose_last_axis(x, eps=eps), params, is_leaf=_is_wnorm_leaf)

class WeightNormWrapper:
    """
    Wrap a Flax Linen model:
      - init(): returns params where each array leaf with ndim>=2 becomes {"g","v"}.
      - apply(): recomposes (w = g * v / ||v||) and calls the inner model.
    """
    def __init__(self, model, *, eps: float = 1e-8, gmin: float | None = None):
        self.model = model
        self.eps = eps
        self.gmin = gmin

    def init(self, key, *args, **kwargs):
        p = self.model.init(key, *args, **kwargs)
        return decompose_tree_last_axis(p, eps=self.eps, gmin=self.gmin)

    def apply(self, params, *args, **kwargs):
        full = recompose_tree_last_axis(params, eps=self.eps)
        return self.model.apply(full, *args, **kwargs)

# ---------------- Optax: project v-updates to tangent space ----------------

def weightnorm_tangential_v(eps: float = 1e-8, radial_lr_scale: float = 0.0) -> optax.GradientTransformation:
    """
    For each {"g","v"} leaf:
      - Compute unit direction s = v / ||v|| (over all axes except last).
      - Split update on v into tangential + radial; keep tangential + radial_lr_scale * radial.
        radial_lr_scale = 0.0 → pure direction change (default).
        radial_lr_scale = 1.0 → no change.
    Leaves that aren’t {"g","v"} are passed through unchanged.
    """

    def init_fn(params):
        return optax.EmptyState()

    def _project_leaf(update, param):
        if not _is_wnorm_leaf(param):
            return update  # pass-through for non-weightnorm leaves

        u = update.get("v", None)
        if u is None:
            return update

        v = param["v"]
        if v.ndim < 2:
            return update  # nothing to do (shouldn't happen for wn leaves)

        # Compute unit directions along all axes except last
        red_axes = tuple(range(v.ndim - 1))
        v_norm = jnp.linalg.norm(v, axis=red_axes, keepdims=True)
        s = v / jnp.maximum(v_norm, eps)  # same broadcast shape as v

        # Radial component: <u, s> * s (inner product over red_axes)
        dot = jnp.sum(u * s, axis=red_axes, keepdims=True)  # shape (1,..,1,out)
        radial = dot * s
        tang = u - radial
        u_new = tang + radial_lr_scale * radial

        new_update = dict(update)
        new_update["v"] = u_new
        # "g" update unchanged
        return new_update

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("params are required for weightnorm_tangential_v")
        new_updates = jtu.tree_map(_project_leaf, updates, params, is_leaf=_is_wnorm_leaf)
        return new_updates, state

    return optax.GradientTransformation(init_fn, update_fn)