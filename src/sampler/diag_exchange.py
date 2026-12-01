from functools import partial
import jax
import jax.numpy as jnp

from netket.graph import AbstractGraph
from netket.sampler.rules.base import MetropolisRule
from netket.sampler.rules.exchange import _compute_different_clusters_mask
from ._compat import compute_clusters
from netket.utils import struct


class DiagonalExchangeRule(MetropolisRule):
    r"""
    Swap a pair (si,sj) on the PHYSICAL part and mirror the same swap on the AUX.
    Proposals are uniform over clusters that differ on BOTH sides.
    """
    clusters: jax.Array  # (n_clusters, 2) int32

    def __init__(
        self,
        doubled_hilbert,
        *,
        physical_graph: AbstractGraph,
        d_max: int = 1,
    ):
        hilbert = doubled_hilbert.physical
        assert physical_graph.n_nodes == hilbert.size, "Pass the *physical* graph"
        clusters = compute_clusters(physical_graph, d_max)  # [[si, sj], ...]
        # store as JAX array so it’s a pytree leaf
        self.clusters = jnp.array(clusters)
        super().__init__()

    def transition(rule, sampler, machine, parameters, state, key, x):
        # x: (n_chains, 2 * n_sites)
        n_chains = x.shape[0]

        x_phys, x_aux = jnp.split(x, 2, axis=-1)

        # mask of allowed clusters on each side
        mask_p = _compute_different_clusters_mask(rule.clusters, x_phys)  # (n_chains, n_clusters)
        mask_a = _compute_different_clusters_mask(rule.clusters, x_aux)   # (n_chains, n_clusters)

        # intersection: both sides must differ for the swap to keep N on both halves
        mask = (mask_p & mask_a).astype(jnp.float64)  # float for probs

        keys = jax.random.split(key, n_chains)

        # Avoid device-wide gathers when indexing inside vmap
        @jax.vmap
        def _update_one(k, x_row, mask_row):
            # number of allowed clusters in the current state
            n_conn = mask_row.sum(axis=-1)  # scalar

            def _do_move(args):
                k, x_row, mask_row = args

                # choose uniformly among allowed clusters
                p = mask_row / n_conn
                cluster = jax.random.choice(
                    k,
                    a=jnp.arange(rule.clusters.shape[0]),
                    p=p,
                )
                si = rule.clusters[cluster, 0]
                sj = rule.clusters[cluster, 1]

                x_phys, x_aux = jnp.split(x_row, 2, axis=-1)

                # swap on phys
                xp_phys = x_phys.at[si].set(x_phys[sj])
                xp_phys = xp_phys.at[sj].set(x_phys[si])
                # mirror swap on aux
                xp_aux = x_aux.at[si].set(x_aux[sj])
                xp_aux = xp_aux.at[sj].set(x_aux[si])
                xp = jnp.concatenate([xp_phys, xp_aux], axis=-1)

                # reverse connectivity in proposed state
                mp2 = _compute_different_clusters_mask(rule.clusters, xp_phys)
                ma2 = _compute_different_clusters_mask(rule.clusters, xp_aux)
                mask2 = (mp2 & ma2).astype(jnp.float64)
                n_conn2 = mask2.sum(axis=-1)

                # MH correction: log q(x|y) - log q(y|x) = log(n_conn) - log(n_conn2)
                # If no reverse move exists, acceptance should be 0 → set -inf.
                log_prob_corr = jnp.where(
                    n_conn2 > 0.0,
                    jnp.log(n_conn) - jnp.log(n_conn2),
                    -jnp.inf,
                )
                return xp, log_prob_corr

            def _no_move(args):
                x_row = args[1]
                return x_row, jnp.array(0.0, dtype=jnp.float64)

            has_moves = n_conn > 0.0
            return jax.lax.cond(has_moves, _do_move, _no_move, (k, x_row, mask_row))

        return _update_one(keys, x, mask)

    def __repr__(self):
        return f"DiagonalExchangeRule(#clusters={int(self.clusters.shape[0])})"