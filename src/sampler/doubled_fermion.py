from netket.sampler import MetropolisSampler
import numpy as np
import jax
import jax.numpy as jnp
from typing import Optional, Any
import numpy as np
import jax.numpy as jnp
import math

from netket.sampler.rules import ExchangeRule
from netket.graph import AbstractGraph
from netket.graph import disjoint_union
from netket.hilbert import SpinOrbitalFermions
from netket.hilbert import AbstractHilbert
from netket.sampler.rules import MetropolisRule
import netket as nk
import netket.experimental as nkx
from netket.utils.types import DType, Array
from netket.utils import struct
import warnings
from typing import Any, Optional
from netket.jax.sharding import sharding_decorator

import jax
import jax.numpy as jnp

from flax import linen as nn

from netket import config
from netket.utils.types import Array, PyTree, PRNGKeyT

from netket.sampler.rules import MetropolisRule
from jax.tree_util import register_pytree_node_class
from netket.hilbert import AbstractHilbert, HomogeneousHilbert
from netket.operator import DiscreteJaxOperator
from netket.sampler.rules.exchange import compute_clusters
from functools import partial

class DoubleFermionRule(MetropolisRule):
    fermion_rule: MetropolisRule
    
    def __init__(
        self, rule: MetropolisRule
    ) -> MetropolisRule:
        if not isinstance(rule, MetropolisRule):
            raise TypeError(
                "The first argument (rule) must be a `MetropolisRule`, "
                f"but you have passed {type(rule)}."
            )
        self.fermion_rule = rule

    def transition(self, sampler, machine, parameters, state, key, σ):
        keys = jax.random.split(key, 3)
        
        x_LR = jnp.split(σ, 2, axis=-1)

        σps = []
        log_prob_corrs = []
        for i in range(2):
            x_side = x_LR[i]
            x_other = x_LR[1 - i]
            σps_i, log_prob_corr_i = self.fermion_rule.transition(
                sampler, machine, parameters, state, keys[i], x_side
            )
            # append the other size
            if i == 0:
                σps_i = jnp.concatenate([σps_i, x_other], axis=-1)
            else:
                σps_i = jnp.concatenate([x_other, σps_i], axis=-1)
            
            σps.append(σps_i)
            log_prob_corrs.append(log_prob_corr_i)

        indices = jax.random.choice(
            keys[-1],
            2,
            shape=(sampler.n_batches,),
            # p=jnp.array([0.5, 0.5]), # equal probability of choosing either side
        )

        # we use shard_map to avoid the all-gather emitted by the batched jnp.take / indexing
        batch_select = sharding_decorator(
            jax.vmap(partial(jnp.take, axis=0)), (True, True)
        )
        σp = batch_select(jnp.stack(σps, axis=1), indices)

        # if not all log_prob_corr are 0, convert the Nones to 0s
        if any(x is not None for x in log_prob_corrs):
            log_prob_corrs = jnp.stack(
                [
                    x if x is not None else jnp.zeros((sampler.n_batches,))
                    for x in log_prob_corrs
                ],
                axis=1,
            )
            log_prob_corr = batch_select(log_prob_corrs, indices)
        else:
            log_prob_corr = None

        return σp, log_prob_corr

    def __repr__(self):
        return f"DoubleFermionRule(rules={self.fermion_rule})"