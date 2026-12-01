from functools import partial
from math import isqrt, sqrt

import jax
from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import lecun_normal, truncated_normal, variance_scaling
from netket.utils.types import DType
from typing import Tuple
import netket as nk

default_kernel_init = lecun_normal()
small_kernel_init = variance_scaling(1e-4, "fan_in", "truncated_normal")

def truncated_normal_cplx(*args, **kwargs):
    def _truncated_normal_cplx(key, shape, dtype):
        real_part = jax.nn.initializers.truncated_normal(*args, **kwargs)(key, shape, nk.jax.dtype_real(dtype))
        imag_part = jax.nn.initializers.truncated_normal(*args, **kwargs)(key, shape, nk.jax.dtype_real(dtype))
        return (real_part + 1j*imag_part).astype(dtype)
    return _truncated_normal_cplx

@partial(jax.vmap, in_axes=(None, 0), out_axes=1)
def roll_1d(spins, shift):
    return jnp.roll(spins, shift, axis=-1)

@partial(jax.vmap, in_axes=(None, 0, None), out_axes=1)
@partial(jax.vmap, in_axes=(None, None, 0), out_axes=1)
def roll_2d(spins, i, j):
    side = isqrt(spins.shape[-1])
    assert side**2 == spins.shape[-1]
    spins = spins.reshape(spins.shape[0], side, side)
    spins = jnp.roll(spins, i, axis=-2)
    spins = jnp.roll(spins, j, axis=-1)
    spins = spins.reshape(spins.shape[0], -1)
    return spins

@partial(jax.vmap, in_axes=(None, 0, None))
def compute_attn(J, x, n_heads):
    n_patches = x.shape[0]
    x = x.reshape(n_patches, n_heads, -1)  # (n_patches, n_heads, d_features_per_head)

    x = x.transpose(1, 0, 2)  # (n_heads, n_patches, d_features_per_head)
    x = jnp.matmul(J, x)
    x = x.transpose(1, 0, 2)  # (n_patches, n_heads, d_features_per_head)

    x = x.reshape(n_patches, -1)  # (n_patches, n_heads * d_features_per_head)
    return x


class FMHA(nn.Module):
    n_hidden: int
    n_heads: int
    L_eff: int
    transl_invariant: bool = True
    two_dimensional: bool = False
    param_dtype: DType = jnp.float64

    def setup(self):
        L_eff = self.L_eff
        if self.two_dimensional:
            n_patches = L_eff**2
        else:
            n_patches = L_eff

        self.V = nn.Dense(
            self.n_hidden,
            param_dtype=self.param_dtype,
            kernel_init=default_kernel_init,
        )

        small_scale = 1e-2 / sqrt(n_patches)
        if self.transl_invariant:
            J = self.param(
                "J",
                truncated_normal_cplx(small_scale),
                (self.n_heads, n_patches),
                self.param_dtype,
            )
            if self.two_dimensional:
                J = roll_2d(J, jnp.arange(L_eff), jnp.arange(L_eff))
                J = J.reshape(self.n_heads, n_patches, n_patches)
            else:
                J = roll_1d(J, jnp.arange(n_patches))
        else:
            J = self.param(
                "J",
                truncated_normal_cplx(small_scale),
                (self.n_heads, n_patches, n_patches),
                self.param_dtype,
            )
        self.J = J

        self.W = nn.Dense(
            self.n_hidden,
            param_dtype=self.param_dtype,
            kernel_init=default_kernel_init,
        )

    def __call__(self, x):
        x = self.V(x)
        x = compute_attn(self.J, x, self.n_heads)
        x = self.W(x)
        return x