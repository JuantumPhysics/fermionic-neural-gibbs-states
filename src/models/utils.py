import jax
import netket.nn as nknn
import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from functools import partial
import netket as nk
from typing import Any
# import netket as nk
from src.utils import safe_log

# default_hidden_act = nknn.reim(nn.gelu)
# default_hidden_act = nknn.reim(nn.leaky_relu)
default_hidden_act = nknn.gelu
default_kernel_init = jax.nn.initializers.kaiming_normal()
default_bias_init = jax.nn.initializers.zeros
default_hidden_dim = 4
default_kernel_size = 3

def glorot_uniform_scale(stddev=1e-3, real=False, **kwargs):
    glorot_init = jax.nn.initializers.glorot_uniform(**kwargs)
    def _glorot_uniform_scale(key, shape, dtype):
        out = glorot_init(key, shape, dtype)*stddev
        if real:
            out = out.real
        return out.astype(dtype)
    return _glorot_uniform_scale

def lecun_normal_scale(stddev=1., real=False, **kwargs):
    lecun_normal = jax.nn.initializers.lecun_normal(**kwargs)
    def _lecun_normal_scale(key, shape, dtype):
        out = lecun_normal(key, shape, dtype)*stddev
        if real:
            out = out.real
        return out.astype(dtype)
    return _lecun_normal_scale

def layers_to_hidden_dims(n_layers, n_hidden):
    if n_layers is None:
        return []
    elif n_layers == 1:
        return []
    else:
        return [n_hidden]*(n_layers-1)
    
class matrix_to_init:
    mat: nk.utils.HashableArray
    std: float
    def __init__(self, mat, std=0):
        self.std = std
        self.mat = nk.utils.HashableArray(np.array(mat))
        
    def __call__(self, key, shape, dtype):
        mat = self.mat.wrapped
        std = self.std
        assert shape == mat.shape, f"shape mismatch: requested={shape} vs matrix={mat.shape}"
        _mat = mat.copy()
        _mat = _mat + std*jax.random.normal(key, shape=mat.shape, dtype=dtype)
        return _mat.astype(dtype)
    
    def __repr__(self):
        return f"matrix_initializer(shape={self.mat.shape}, dtype={self.mat.dtype})"

@partial(jax.jit, static_argnames=("hilbert", "graph"))
def to_spin_grid(hilbert, graph, x):
    """ SHOULD DO THIS DIFFERENTLY, USING CORRECT INDEXING """
    batch_shape = x.shape[:-1]
    grid_shape = tuple(graph.extent)
    # n_spin_sectors = hilbert.n_spin_subsectors
    n_chunks = x.shape[-1] // graph.n_nodes
    x_spins = jnp.split(x, n_chunks, axis=-1)
    x = jnp.stack(x_spins, axis=-1)
    x = x.reshape(*batch_shape, *grid_shape, n_chunks)
    return x


@partial(jax.jit, static_argnames=("hilbert", "graph"))
def from_spin_grid(hilbert, graph, x):
    """ SHOULD DO THIS DIFFERENTLY, USING CORRECT INDEXING (now we do inverse of the above) """
    batch_shape = x.shape[:(-1-graph.ndim)]
    grid_shape = tuple(graph.extent)
    grid_size = np.prod(grid_shape)
    # assert grid_size == hilbert.n_orbitals
    x = x.reshape(*batch_shape, grid_size, x.shape[-1])
    return x

# from dataclasses import dataclass
from typing import Callable

# @dataclass
class LogModule(nn.Module):
    model: Any
    
    @nn.compact
    def __call__(self, *args, **kwargs):
        y = self.model(*args, **kwargs)
        return safe_log(y)
    
@jax.jit
def logdetexp_cmplx(logA):
    r""" 
    Generalization of logdet when the arguments are given in logspace. 
        
        We use the property that for an N \times N matrix 
        \det (cA) = c^N \det A
        so
        \logdet (cA) = N \log(c) + \logdet A
        
        In logspace we have (B = logA)
        \det A = \det exp(B)
        
        So
        
        \logdet (cA) 
        = N*log(c) + \logdet A 
        = N*log(c) + \logdet exp(B)
        or
        \logdet (cA)
        = \logdet (exp(B + log(c)))
        = N*log(c) + \logdet exp(B)
        
        So we can always remove part of B to stabilize and multiply in the end
        
        So, we compute in a more stable way
        
        Log[Det[Exp[logA]]], where below we take a=logA
    """
    if logA.ndim > 2:
        return jax.vmap(logdetexp_cmplx)(logA)
    N = logA.shape[-1]
    assert logA.shape[-2] == N, "must be of shape (..., N, N)"
    # if N == 1:
    #     return logA[0,0]
    logA_max = jnp.max(logA.real)
    logA_max = jax.lax.stop_gradient(logA_max)
    logA_shift = logA - jnp.where(jnp.isneginf(logA_max), jnp.inf, logA_max)
    Ashift = jnp.exp(logA_shift)
    return N*logA_max + nk.jax.logdet_cmplx(Ashift)

def logdetexp_cmplx_rowcol(logA):
    """
    Row-then-column stabilized logdet(exp(logA)).
    Subtract row-wise max, then col-wise max (both stop_gradient),
    and add back their sums to the logdet.
    """
    def _single(M):
        N = M.shape[-1]
        R = jnp.real(M)

        # Row max per i, keepdims for broadcasting
        r = jnp.max(R, axis=1, keepdims=True)
        r = jnp.where(jnp.isfinite(r), r, 0.0)
        r = jax.lax.stop_gradient(r)
        M1 = M - r

        # Column max per j (after row shift)
        Rc = jnp.real(M1)
        c = jnp.max(Rc, axis=0, keepdims=True)
        c = jnp.where(jnp.isfinite(c), c, 0.0)
        c = jax.lax.stop_gradient(c)
        M2 = M1 - c

        A = jnp.exp(M2)
        # Optional linear-domain floor
        # eps = 0.0  # or small positive like 1e-12
        # A = A + eps * jnp.eye(N, dtype=A.dtype)

        ld = nk.jax.logdet_cmplx(A)
        # det scaling: subtracting r scales rows by e^{-r_i}; subtracting c scales
        # cols by e^{-c_j}; so add back sum(r)+sum(c) to logdet.
        adj = jnp.sum(r) + jnp.sum(c)
        return ld + adj

    if logA.ndim > 2:
        return jax.vmap(logdetexp_cmplx_rowcol)(logA)
    return _single(logA)

@jax.jit
def sum_in_logspace(*arrays, b=None):
    if len(arrays) == 1:
        if b is not None:
            raise NotImplementedError('todo')
        return arrays[0]
    arrays = jnp.broadcast_arrays(*arrays)
    a = jnp.stack(arrays, axis=-1)
    if b is not None:
        assert isinstance(b, (tuple, list))
        b = list(map(jnp.asarray, b))
        b = jnp.broadcast_arrays(*b)
        b = jnp.stack(b, axis=-1)
    return nk.jax.logsumexp_cplx(a, b=b, axis=-1)