from functools import partial
from math import isqrt

import jax
from flax import linen as nn
from jax import numpy as jnp
from netket.nn import log_cosh
from netket.utils.types import DType
from typing import Any
import netket.nn as nknn

from .attentions import FMHA, default_kernel_init, small_kernel_init

default_hidden_dim = 16

@partial(jax.vmap, in_axes=(0, None, None))
def extract_patches_1d(x, L_eff, b):
    return x.reshape(L_eff, b)


@partial(jax.vmap, in_axes=(0, None, None))
def extract_patches_2d(x, L_eff, b):
    x = x.reshape(L_eff, b, L_eff, b)  # (L_eff, b, L_eff, b)
    x = x.transpose(0, 2, 1, 3)  # (L_eff, L_eff, b, b)
    x = x.reshape(L_eff**2, -1)  # (L_eff * L_eff, b * b)
    return x


class Embed(nn.Module):
    d_features: int
    L_eff: int
    b: int
    two_dimensional: bool
    param_dtype: DType = jnp.float64

    def setup(self):
        if self.two_dimensional:
            self.extract_patches = extract_patches_2d
        else:
            self.extract_patches = extract_patches_1d

        self.embed = nn.Dense(
            self.d_features,
            param_dtype=self.param_dtype,
            kernel_init=default_kernel_init,
        )

    def __call__(self, x):
        x = self.extract_patches(x, self.L_eff, self.b)
        x = self.embed(x)
        return x


class EncoderBlock(nn.Module):
    d_features: int
    n_heads: int
    L_eff: int
    transl_invariant: bool
    two_dimensional: bool
    param_dtype: DType = jnp.float64

    def setup(self):
        self.layer_norm_1 = nn.LayerNorm(param_dtype=self.param_dtype)
        self.layer_norm_2 = nn.LayerNorm(param_dtype=self.param_dtype)

        self.attn = FMHA(
            n_hidden=self.d_features,
            n_heads=self.n_heads,
            L_eff=self.L_eff,
            transl_invariant=self.transl_invariant,
            two_dimensional=self.two_dimensional,
            param_dtype=self.param_dtype,
        )

        self.ff = nn.Sequential(
            [
                nn.Dense(
                    2 * self.d_features,
                    param_dtype=self.param_dtype,
                    kernel_init=default_kernel_init,
                ),
                nknn.reim(nn.leaky_relu), # +- original?
                # nknn.reim(nn.gelu),
                nn.Dense(
                    self.d_features,
                    param_dtype=self.param_dtype,
                    kernel_init=small_kernel_init,
                ),
            ]
        )

    def __call__(self, x):
        x = x + self.attn(self.layer_norm_1(x))
        x = x + self.ff(self.layer_norm_2(x))
        return x


class Encoder(nn.Module):
    n_layers: int
    d_features: int
    n_heads: int
    L_eff: int
    transl_invariant: bool
    two_dimensional: bool
    param_dtype: DType = jnp.float64

    def setup(self):
        self.layers = [
            EncoderBlock(
                d_features=self.d_features,
                n_heads=self.n_heads,
                L_eff=self.L_eff,
                transl_invariant=self.transl_invariant,
                two_dimensional=self.two_dimensional,
                param_dtype=self.param_dtype,
            )
            for _ in range(self.n_layers)
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class OutputHead(nn.Module):
    b: int
    two_dimensional: bool
    param_dtype: DType = jnp.float64

    def setup(self):
        self.unembed = nn.Dense(
            self.b**2 * 2 if self.two_dimensional else self.b * 2,
            param_dtype=self.param_dtype,
            kernel_init=small_kernel_init,
        )

    def __call__(self, x):
        x = self.unembed(x)
        x = x.reshape(x.shape[0], -1, 2)
        amp, phase = jnp.split(x, 2, axis=-1)
        x = amp + 1j * phase
        log_psi = log_cosh(x).squeeze(axis=-1).sum(axis=-1)
        return log_psi


class ViT(nn.Module):
    n_layers: int
    d_features: int
    n_heads: int
    V: int
    b: int
    transl_invariant: bool
    two_dimensional: bool
    param_dtype: DType = jnp.float64
    unembed: bool = True
    embed: bool = True

    def setup(self):
        assert self.d_features % self.n_heads == 0

        V = self.V
        b = self.b
        if self.two_dimensional:
            L_eff = isqrt(V // b**2)
            assert (L_eff * b) ** 2 == V
        else:
            L_eff = V // b
            assert L_eff * b == V

        #assert jnp.issubdtype(self.param_dtype, jnp.floating)

        if self.embed:
            self.patches_and_embed = Embed(
                d_features=self.d_features,
                L_eff=L_eff,
                b=b,
                two_dimensional=self.two_dimensional,
                param_dtype=self.param_dtype,
            )

        self.encoder = Encoder(
            n_layers=self.n_layers,
            d_features=self.d_features,
            n_heads=self.n_heads,
            L_eff=L_eff,
            transl_invariant=self.transl_invariant,
            two_dimensional=self.two_dimensional,
            param_dtype=self.param_dtype,
        )

        if self.unembed:
            self.output = OutputHead(
                b=b, two_dimensional=self.two_dimensional, param_dtype=self.param_dtype
            )

    def __call__(self, x):
        if self.embed:
            x = self.patches_and_embed(x)
        x = self.encoder(x)
        if self.unembed:
            x = self.output(x)
        return x