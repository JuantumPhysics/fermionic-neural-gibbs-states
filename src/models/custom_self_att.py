import jax
import jax.numpy as jnp
import flax.linen as nn
import jax.numpy as jnp
import flax
import numpy as np
from functools import partial, cache
import flax.linen as nn
from typing import Any, Callable, Sequence
from einops import rearrange

import netket as nk
import netket.nn as nknn
from netket.utils.types import NNInitFunc
import netket.experimental as nkx
from netket.hilbert import SpinOrbitalFermions
from netket.hilbert import AbstractHilbert
from netket.graph import Graph
from netket.utils.types import NNInitFunc, DType
from .custom_vit import get_translations_from_0

class CustomSelfAttention(nn.Module):
    graph: nk.graph.Graph
    hidden_dim: int = 16  # in total over all heads
    n_heads: int = 2
    param_dtype: DType = jnp.float64
    n_layers: int = 2
    embed: bool = False
    unembed: bool = False
    transl_inv: bool = True
    
    @nn.compact
    def __call__(self, x):
        assert not self.unembed, "TODO"
        assert self.transl_inv, "TODO"
        assert x.ndim == 3, f"expected input to be of shape (..., n_sites, dim), got {x.shape}"
        if self.embed:
            x = nn.Dense(self.hidden_dim, param_dtype=self.param_dtype, name="Embedding")(x)
        else:
            assert x.shape[-1] == self.hidden_dim, f"expected input to be of shape (..., n_sites, {self.hidden_dim}), got {x.shape}"
        for _ in range(self.n_layers):
            y = x + Attn(self.graph, n_heads=self.n_heads, hidden_dim=self.hidden_dim, transl_inv=self.transl_inv, param_dtype=self.param_dtype)(x)
            x = y + FFN(param_dtype=self.param_dtype)(y)
        return x

class Attn(nn.Module):
    graph: nk.graph.Graph
    transl_inv: bool = True
    n_heads: int = 2
    hidden_dim: int = 16
    param_dtype: DType = jnp.float64
    
    @nn.compact
    def __call__(self, x):
        # input x is of shape (..., n_sites, dim)
        x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
        out = GraphAwareMultiHeadSelfAttention(
            self.graph,
            transl_inv=self.transl_inv,
            n_heads=self.n_heads,
            hidden_dim=self.hidden_dim,
            param_dtype=self.param_dtype,
        )(x)
        assert out.shape == x.shape, f"expected output shape to be {x.shape}, got {out.shape}"        
        return out
    
class FFN(nn.Module):
    activation: Callable = nn.silu
    param_dtype: DType = jnp.float64
    
    @nn.compact
    def __call__(self, x):
        # input x is of shape (..., n_sites, dim)
        hidden_dim = x.shape[-1] # does not compress
        x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
        x = nn.Dense(hidden_dim*2, param_dtype=self.param_dtype)(x)
        x = self.activation(x)
        x = nn.Dense(hidden_dim, param_dtype=self.param_dtype)(x)
        return x



from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Literal

class GraphAwareMultiHeadSelfAttention(nn.Module):
    graph: nk.graph.Graph  # must provide .n_nodes
    transl_inv: bool = True
    n_heads: int = 2

    # Output dim; defaults to input dim
    hidden_dim: Optional[int] = None

    # Parameter dtype (compute dtype follows inputs unless you also set dtype=)
    param_dtype: jnp.dtype = jnp.float64

    # Alpha init (zero => no effect at init if centered; downweight if uncentered)
    alpha_init: Callable = nn.initializers.zeros
    alpha_mode: Literal["log_sigmoid", "log_softplus"] = "log_softplus"
    center_alpha_at_zero: bool = True      # make transform(0) == 0

    def _alpha_transform(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Return the *log-mask* to be added to logits (not passed through another log/σ).
        - 'log_sigmoid':  log σ(x) ∈ (-∞, 0]; (optionally centered so x=0 → 0)
        - 'log_softplus': log softplus(x) ∈ (-∞, +∞); (optionally centered so x=0 → 0)
        """
        if self.alpha_mode == "log_sigmoid":
            a = jax.nn.log_sigmoid(x)  # (-inf, 0]
            if self.center_alpha_at_zero:
                a0 = jax.nn.log_sigmoid(jnp.array(0.0, dtype=self.param_dtype))
                a = a - a0             # transform(0)=0 (permits mild upweight if x>0)
            return a
        elif self.alpha_mode == "log_softplus":
            a = jnp.log(jax.nn.softplus(x))  # (-inf, +inf)
            if self.center_alpha_at_zero:
                a0 = jnp.log(jax.nn.softplus(jnp.array(0.0, dtype=self.param_dtype)))  # log(log 2)
                a = a - a0                       # transform(0)=0
            return a
        else:
            raise ValueError(f"Unknown alpha_mode: {self.alpha_mode}")

    @nn.compact
    def __call__(self, inputs: jnp.ndarray) -> jnp.ndarray:
        """Deterministic, no mask/dropout. inputs: [batch, length, dim] with length == graph.n_nodes."""
        assert inputs.ndim == 3, f"expected [B, L, D], got {inputs.shape}"
        B, L, D_in = inputs.shape
        assert hasattr(self.graph, "n_nodes")
        assert L == self.graph.n_nodes, f"{L=} must equal graph.n_nodes={self.graph.n_nodes}"

        features = self.hidden_dim if self.hidden_dim is not None else D_in
        assert features % self.n_heads == 0, "`features` must be divisible by n_heads"
        head_dim = features // self.n_heads

        # Projections -> [B, L, H, Hd]
        q = nn.DenseGeneral((self.n_heads, head_dim), param_dtype=self.param_dtype, name="q_proj")(inputs)
        k = nn.DenseGeneral((self.n_heads, head_dim), param_dtype=self.param_dtype, name="k_proj")(inputs)
        v = nn.DenseGeneral((self.n_heads, head_dim), param_dtype=self.param_dtype, name="v_proj")(inputs)

        # Graph-based additive bias alpha for logits, shape [H, L, L]
        if self.transl_inv:
            alpha = self.param("alpha", self.alpha_init, (self.n_heads, self.graph.n_nodes), self.param_dtype)
            TR = jnp.asarray(get_translations_from_0(self.graph), dtype=jnp.int32)  # [L, L] indices
            alpha = jnp.take(alpha, TR, axis=1)  # -> [H, L, L]
        else:
            alpha = self.param(
                "alpha", self.alpha_init,
                (self.n_heads, self.graph.n_nodes, self.graph.n_nodes),
                self.param_dtype
            )
        assert alpha.shape == (self.n_heads, self.graph.n_nodes, self.graph.n_nodes)

        # Transform once to a *log-mask*; add directly to logits (no second log/σ)
        alpha = self._alpha_transform(alpha)  # [H, L, L]

        # Scaled dot-product attention (deterministic)
        scale = 1.0 / jnp.sqrt(jnp.asarray(head_dim, dtype=inputs.dtype))
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) * scale

        # α acts as a log-mask outside the exponential of softmax
        logits = logits + alpha[None, :, :, :]  # broadcast over batch

        attn = nn.softmax(logits, axis=-1)
        y = jnp.einsum("bhqk,bkhd->bqhd", attn, v)  # [B, L, H, Hd]

        y = y.reshape(B, L, features)
        out = nn.Dense(features, param_dtype=self.param_dtype, name="out_proj")(y)
        return out