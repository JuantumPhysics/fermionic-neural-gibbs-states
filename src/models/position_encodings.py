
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
try:
    from netket.hilbert import SpinOrbitalFermions
except ImportError:
    from netket.experimental.hilbert import SpinOrbitalFermions
from netket.utils.types import NNInitFunc, DType
from netket import jax as nkjax

from functools import partial
import warnings

class DistanceEncoding:
    def __init__(self, graph=None, extra=True):
        L = np.array(graph.extent, dtype=int)[0]
        assert all((l == L) for l in graph.extent), "only meant for squares for now"
        self.extra = extra
        self.extent = tuple(graph.extent)
        
    def __repr__(self):
        return f"DistanceEncoding()"

    def __call__(self, positions):
        # assert self.linear
        return _get_distance_features(positions, self.extent, periodic=True, standardize=True, extra=self.extra)
    
class PositionEncoding:
    def __init__(self, graph=None, extra=True):
        L = np.array(graph.extent, dtype=int)[0]
        assert all((l == L) for l in graph.extent), "only meant for squares for now"
        self.extra = extra
        self.extent = tuple(graph.extent)
        
    def __repr__(self):
        return f"PositionEncoding()"
    
    def __call__(self, positions):
        return _get_grid_features(positions, self.extent, periodic=True, standardize=True, extra=self.extra)
    

@partial(jax.jit, static_argnames=("periodic", "extent", "standardize", "extra"))
def _get_grid_features(positions, extent, periodic=True, standardize=True, extra=True):
    # positions = jnp.rint(positions).astype(int)
    # L = jnp.max(positions, axis=0) + 1
    L = extent[0]
    assert periodic
    # for n in range(1, L):
    #     y = np.cos(2*np.pi/L*n*x)
    #     plt.plot(x, y, label=f"{n} c", linestyle='--')
    #     y = np.sin(2*np.pi/L*n*x)
    #     plt.plot(x, y, label=f"{n} s")
    # plt.legend()
    # plt.show()
    two_pi_L = 2 * jnp.pi / L
    if extra:
        facs = jnp.arange(1, L)
    else:
        facs = jnp.arange([1])
    fc = jnp.concatenate([jnp.cos(n*two_pi_L*positions) for n in facs], axis=-1)
    fs = jnp.concatenate([jnp.sin(n*two_pi_L*positions) for n in facs], axis=-1)
    return jnp.concatenate([fc, fs], axis=-1) / jnp.sqrt(2)
    # rp_grid = [n_sites, 2*sdim]
    
    
    
    
@partial(jax.jit, static_argnames=("periodic", "extent", "standardize", "extra"))
def _get_distance_features(positions, extent, periodic=True, standardize=True, extra=True):
    L = extent[0]
    dist_vecs = positions[:,None,:] - positions[None,:,:]
    dists = jnp.linalg.norm(dist_vecs, axis=-1, keepdims=True)
    print("dist_vecs = ", dist_vecs.shape)
    print("dists = ", dists.shape)
    assert periodic
    pi_L = jnp.pi / L
    twopi_L = 2*pi_L
    
    # norm distance
    # for n in range(1, L//2+1):
    #     y = np.sin(np.pi/L*n*x_norm)
    #     plt.plot(x_norm, y, label=f"{n}")
    # plt.legend()
    # plt.show()
    if extra:
        facs = jnp.arange(1, L // 2 + 1)
    else:
        facs = jnp.array([1])
    f1 = jnp.concatenate(
        [jnp.sin(n*pi_L*dists) for n in facs],
        axis=-1
    )

    # for n in range(1, L//2+1):
    #     y = np.sin(2*np.pi/L*n*x)
    #     plt.plot(x, y, label=f"{n}")
    # plt.legend()
    # plt.show()
    if extra:
        facs = np.arange(1, L // 2 + 1)
    else:
        facs = np.array([1])
    f2 = jnp.concatenate(
        [jnp.sin(n*twopi_L*dist_vecs) for n in facs],
        axis=-1
    )
    return jnp.concatenate([f1, f2], axis=-1) / jnp.sqrt(2)
