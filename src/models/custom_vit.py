import flax.linen as nn
from netket.utils.types import NNInitFunc
from typing import Any, Callable, Sequence
from functools import partial
import netket.experimental as nkx
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import jax.numpy as jnp
import netket.nn as nknn
from functools import partial
import netket as nk
from netket.hilbert import SpinOrbitalFermions
from netket.hilbert import AbstractHilbert
from netket.graph import Graph
from netket.utils.types import NNInitFunc, DType
from functools import cache
from einops import rearrange

class CustomViT(nn.Module):
    """
        Using this thing to take the ViT a bit more seriously, currently without patching.
    """
    graph: Graph
    hidden_dim: float = 8 # per head
    n_heads: int = 2
    n_layers: int = 1
    embed: bool = True
    unembed: bool = True
    transl_inv: bool = True
    kernel_init: NNInitFunc = nn.initializers.he_normal()
    unembed_kernel_init: NNInitFunc = nn.initializers.variance_scaling(0.01, "fan_in", "truncated_normal")
    activation: Callable = nk.nn.gelu
    ffn_mult: int = 4  # FFN intermediate width multiplier (default 4 = standard ViT)
    param_dtype: DType = jnp.float64
    
    @nn.compact
    def __call__(self, x):
        assert x.ndim == 3, f"got {x.shape}"
        assert x.shape[1] == self.graph.n_nodes, f"got {x.shape}"
        if self.embed:
            # bring to same dimension
            x = nn.Dense(self.hidden_dim, param_dtype=self.param_dtype, kernel_init=self.kernel_init, name="ViTEmbedding")(x)
        for _ in range(self.n_layers):
            
            # attention part
            x0 = x.copy()
            x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
            x = FMHA(
                self.graph,
                hidden_dim=self.hidden_dim,
                n_heads=self.n_heads,
                transl_inv=self.transl_inv,
                kernel_init=self.kernel_init,
                param_dtype=self.param_dtype,
            )(x)
            x += x0
            
            # embedding part
            x0 = x.copy()
            x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
            x = nn.Sequential([
                nn.Dense(self.ffn_mult*self.hidden_dim, kernel_init=self.kernel_init, param_dtype=self.param_dtype),
                self.activation,
                nn.Dense(self.hidden_dim, kernel_init=self.kernel_init, param_dtype=self.param_dtype),
            ])(x)
            x += x0
            
        if self.unembed:
            # x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
            x_real = nn.Dense(self.hidden_dim, kernel_init=self.unembed_kernel_init, param_dtype=self.param_dtype)(x)
            # x_real = nn.LayerNorm(param_dtype=self.param_dtype)(x_real)
            x_imag = nn.Dense(self.hidden_dim, kernel_init=self.unembed_kernel_init, param_dtype=self.param_dtype)(x)
            # x_imag = nn.LayerNorm(param_dtype=self.param_dtype)(x_imag)
            x = x_real + 1j*x_imag
            x = nk.nn.activation.log_cosh(x)
            x = jnp.sum(x, axis=-1)            
        return x
            
class FMHA(nn.Module):
    graph: Graph
    hidden_dim: float = 8 # divide per head
    n_heads: int = 2
    transl_inv: bool = True
    kernel_init: NNInitFunc = nn.initializers.he_normal()
    alpha_init: NNInitFunc = None
    param_dtype: DType = jnp.float64            

    @nn.compact
    def __call__(self, x):
        assert x.ndim == 3, f"got {x.shape}"
        assert x.shape[1] == self.graph.n_nodes, f"got {x.shape}"
        # make alpha_{i,j}
        
        alpha_init = self.alpha_init
        if alpha_init is None: # default
            alpha_init = nn.initializers.variance_scaling(
                1e-2, # doing normalizaiton below
                # 1e-2/np.sqrt(self.graph.n_nodes),
                "fan_in", 
                "truncated_normal"
            )
            
        if self.transl_inv:
            # we parametrize essentially alpha_{0,j}
            alpha = self.param("alpha", alpha_init, (self.n_heads, self.graph.n_nodes), self.param_dtype)
            # now set it in the right form to have alpha_{i,j}, taking translation invariance into account
            # here we will use the actual translation symmetry operations to do this (it's much more general, but maybe slower)
            TR = get_translations_from_0(self.graph) # verified
            alpha = alpha[:, TR] # check that this does the correct thing!
        else:
            alpha = self.param("alpha", alpha_init, (self.n_heads, self.graph.n_nodes, self.graph.n_nodes), self.param_dtype)
        assert alpha.shape == (self.n_heads, self.graph.n_nodes, self.graph.n_nodes)
        alpha /= jnp.sqrt(self.graph.n_nodes)
        
        # implementation using arange, from the tutorial
        v = nn.Dense(self.hidden_dim, kernel_init=self.kernel_init, param_dtype=self.param_dtype)(x)
        v = rearrange(v, 'batch n_patches (n_heads d_eff) -> batch n_patches n_heads d_eff', n_heads=self.n_heads)
        v = rearrange(v, 'batch n_patches n_heads d_eff -> batch n_heads n_patches d_eff')
        x = jnp.matmul(alpha, v)
        x = rearrange(x, 'batch n_heads n_patches d_eff  -> batch n_patches n_heads d_eff')
        x = rearrange(x, 'batch n_patches n_heads d_eff ->  batch n_patches (n_heads d_eff)')
        x = nn.Dense(self.hidden_dim, kernel_init=self.kernel_init, param_dtype=self.param_dtype)(x)        
        return x
    
@partial(jax.jit, static_argnames=("graph",))
def get_translations_from_0(graph):
    """
        Generate the translations, but in order such that we have 0 at site i for translation i
        Two dimensional output
    """
    idxs = np.array(graph.translation_group(), dtype=jnp.int64)
    # check where 0
    idx0 = np.where(idxs == 0)[1].flatten()
    assert idx0.size == graph.n_nodes
    # now just reshuffle with these indices
    idxs = idxs[idx0, :]
    return idxs
    