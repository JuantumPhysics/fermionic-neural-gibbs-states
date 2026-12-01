import jax
import jax.numpy as jnp
from jax import tree_util as jtu
import optax

class WeightNormWrapper:
    """
    Wrap a Flax Linen model:
      - init(): returns params where each array leaf with ndim>=2 becomes {"g","v"}.
      - apply(): recomposes (w = g * v / ||v||) and calls the inner model.
    """
    def __init__(self, model, *, eps: float = 1e-10):
        self.model = model
        self.eps = eps

    def init(self, key, *args, **kwargs):
        return self.model.init(key, *args, **kwargs)

    def apply(self, params, *args, **kwargs):
        full = rescale_to_unit(params, eps=self.eps)
        return self.model.apply(full, *args, **kwargs)

def rescale_to_unit(p, eps=1e-10):
    def _rescale(x):
        if x.ndim < 2:
            return x
        else:
            return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + eps)
    return jax.tree.map(_rescale, p)