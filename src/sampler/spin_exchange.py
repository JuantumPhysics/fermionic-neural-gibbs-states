from netket.sampler import MetropolisSampler
import numpy as np
import jax
import jax.numpy as jnp
from typing import Optional, Any
import numpy as np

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
from ._compat import compute_clusters
from functools import partial

class FermionSpinExchangeRule(MetropolisRule):
    """
        Rule for exchanging fermions with opposite spins.
        This effectively simplements the term
        S+_i S-_j + S-_i S+_j for (i,j) in the cluster.
        Hence, only exchages sites that are singly occupied.
    """
    clusters: jax.Array
    _n_nodes: int = struct.field(pytree_node=False)


    def __init__(
        self,
        hilbert : SpinOrbitalFermions,
        *,
        graph: AbstractGraph | None = None,
        d_max: int = 1,
    ):
        assert hilbert.n_spin_subsectors == 2, "only works in this case, use MetropolisHopRule otherwise"
        assert graph is not None, "provide the graph"
        
        # exchange nodes are nearest neighbor sites at different spins (!!!)
        clusters = compute_clusters(graph, d_max)
        self.clusters = jnp.array(clusters)
        self._n_nodes = graph.n_nodes
                
    def transition(rule, sampler, machine, parameters, state, key, x):
        n_chains = x.shape[0]
        assert x.ndim == 2

        exchangable_clusters = _compute_exchangable_clusters_mask(rule.clusters, x, rule._n_nodes)
        keys = jnp.asarray(jax.random.split(key, n_chains))

        # we use shard_map to avoid the all-gather coming from the batched jnp.take / indexing
        @partial(sharding_decorator, sharded_args_tree=(True, True, True))
        @jax.vmap
        def _update_samples(key, x, exchangable_clusters):
            # pick a random cluster, taking into account the mask
            n_conn = exchangable_clusters.sum(axis=-1)
            cluster = jax.random.choice(
                key,
                a=jnp.arange(rule.clusters.shape[0]),
                p=exchangable_clusters,
                replace=True,
            )
            
            # sites to be exchanged
            iup = rule.clusters[cluster, 0]
            jup = rule.clusters[cluster, 1]
            idn = iup + rule._n_nodes
            jdn = jup + rule._n_nodes
                        
            # in general we flip all, the mask says it's a valid one
            xp = x.at[iup].apply(_flip)
            xp = xp.at[jup].apply(_flip)
            xp = xp.at[idn].apply(_flip)
            xp = xp.at[jdn].apply(_flip)

            # compute the number of connected sites
            exchangable_clusters_proposed = _compute_exchangable_clusters_mask(rule.clusters, xp, rule._n_nodes)

            n_conn_proposed = exchangable_clusters_proposed.sum(axis=-1)
            log_prob_corr = jnp.log(n_conn) - jnp.log(n_conn_proposed)
            
            # MetropolisSampler does the following, so correct log_prob_corr if there are no connected elements
            # if log_prob_correction is not None:
            #     do_accept = uniform < jnp.exp(
            #         proposal_log_prob - s["log_prob"] + log_prob_correction
            #     )
            # In that case we never accept anything, which we do by setting the exp to 0
            # or in other words, log_prob_correction = -jnp.inf
            # on the other hand, if the n_conn_proposed = 0, we will have no chance of getting back
            # in that case we want the exponential to be maximal
            # order between the two is very important to check
            # log_prob_corr = jnp.where(n_conn_proposed == 0, +jnp.inf, log_prob_corr) # correction
            # NOTE: we can always go back by doing the same exchange
            log_prob_corr = jnp.where(n_conn == 0, -jnp.inf, log_prob_corr) # correction
            # note that if both are 0, we simply will not accept the sample, the n_conn=0 gets priority
            return xp, log_prob_corr

        return _update_samples(keys, x, exchangable_clusters)

    def __repr__(self):
        return f"FermionSpinExchangeRule(# of clusters: {len(self.clusters)})"
    
@partial(jax.jit, static_argnames=("n_nodes",))
def _compute_exchangable_clusters_mask(clusters, x, n_nodes):
    # both modes must be occupied in order to switch them !
    if jnp.issubdtype(x, jnp.bool) or jnp.issubdtype(x, jnp.integer):
        pass
    else:
        x = jnp.isclose(x, 1)
    
    iup = clusters[:,0]
    jup = clusters[:,1]
    idn = iup + n_nodes
    jdn = jup + n_nodes
    
    # first flip
    cond1 = (x[...,iup] == 1) & (x[...,jdn] == 1) & (x[...,idn] == 0) & (x[...,jup] == 0)
    cond2 = (x[...,idn] == 1) & (x[...,jup] == 1) & (x[...,iup] == 0) & (x[...,jdn] == 0)
    
    # one of both must hold, since we have two terms in the exchange
    return cond1 | cond2

@jax.jit
def _flip(x):
    if jnp.issubdtype(x.dtype, bool):
        return ~x
    else:
        return 1-x



def MetropolisFermionSpinExchange(
    hilbert,
    *,
    graph=None,
    d_max=1,
    p_exch=0.5,
    dtype=np.int8,
    **kwargs,
) -> MetropolisSampler:
    from netket.sampler.rules import FermionHopRule, MultipleRules
    assert graph.n_nodes == hilbert.n_orbitals

    hop_rule = FermionHopRule(
        hilbert,
        graph=graph,
        d_max=d_max,
        spin_symmetric=True,
    )
    if hilbert.n_spin_subsectors == 1:
        rule = hop_rule
    elif hilbert.n_spin_subsectors == 2:
        exch_rule = FermionSpinExchangeRule(
            hilbert,
            graph=graph,
            d_max=d_max,
        )
        rule = MultipleRules(
            rules=(hop_rule, exch_rule),
            probabilities=(1-p_exch, p_exch)
        )
    else:
        raise NotImplementedError("Not implemented for this spin.")

    return MetropolisSampler(hilbert, rule, dtype=dtype, **kwargs)        