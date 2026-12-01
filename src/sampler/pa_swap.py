from functools import partial
from netket.jax.sharding import sharding_decorator
import jax
import numpy as np

from jax import numpy as jnp

from netket.graph import AbstractGraph
from netket.hilbert import SpinOrbitalFermions
from netket.sampler.rules.base import MetropolisRule

from netket.sampler.rules.exchange import compute_clusters, _compute_different_clusters_mask
from netket.utils import struct


class PASwapRule(MetropolisRule):
    def __init__(
        self,
    ):
        super().__init__()

    def transition(rule, sampler, machine, parameters, state, key, x):
        n_chains = x.shape[0]
        
        x_phys, x_aux = jnp.split(x, 2, axis=-1)
        xout = jnp.concatenate([x_aux, x_phys], axis=-1)
        log_prob_corr = None

        return xout, log_prob_corr

    def __repr__(self):
        return f"PASwapRule()"
