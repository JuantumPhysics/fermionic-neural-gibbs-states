from functools import partial
import jax
import numpy as np
from jax import numpy as jnp
from netket.graph import AbstractGraph
from netket.hilbert import SpinOrbitalFermions
from netket.sampler.rules.base import MetropolisRule

from netket.sampler.rules.exchange import _compute_different_clusters_mask
from ._compat import compute_clusters
from netket.utils import struct

class DiagonalExchangeAnchoredRule(MetropolisRule):
    """
    Double-swap rule for a TFD state, anchored on one replica.

    - Choose uniformly among cluster-pairs that are "different" on the ANCHOR side.
    - Propose swapping the two sites on BOTH replicas.
    - If the chosen pair is not "different" on the non-anchor side, reject early (no move).
    - Hastings correction uses only anchor-side connectivity:
        log_prob_corr = log(n_anchor_before) - log(n_anchor_after).

    Instantiate twice and mix with MultipleRules to keep replica symmetry:
        rule_phys = DiagonalExchangeAnchoredRule(..., anchor_phys=True)
        rule_aux  = DiagonalExchangeAnchoredRule(..., anchor_phys=False)
        rule = nk.sampler.rules.MultipleRules((rule_phys, rule_aux), (0.5, 0.5))
    """
    clusters: jax.Array       # shape: (n_clusters, 2)
    anchor_phys: bool = struct.field(pytree_node=False)         # True: anchor phys; False: anchor aux

    def __init__(
        self,
        doubled_hilbert,
        *,
        physical_graph: AbstractGraph,
        d_max: int = 1,
        anchor_phys: bool = True,
    ):
        # physical_graph should have n_nodes == doubled_hilbert.physical.size
        assert physical_graph.n_nodes == doubled_hilbert.physical.size, \
            "Provide the PHYSICAL graph only (not doubled)."

        clusters = compute_clusters(physical_graph, d_max)  # (n_clusters, 2)
        self.clusters = jnp.array(clusters)
        self.anchor_phys = bool(anchor_phys)

    def transition(rule, sampler, machine, parameters, state, key, x):
        n_chains = x.shape[0]

        # Split once for masks computed in batch
        x_phys, x_aux = jnp.split(x, 2, axis=-1)
        mask_phys = _compute_different_clusters_mask(rule.clusters, x_phys)  # (n_chains, n_clusters)
        mask_aux  = _compute_different_clusters_mask(rule.clusters, x_aux)   # (n_chains, n_clusters)

        keys = jnp.asarray(jax.random.split(key, n_chains))

        @jax.vmap
        def _one_chain(k, x_row, m_phys_row, m_aux_row):
            # Pick anchor view
            if rule.anchor_phys:
                x_anchor, x_other = jnp.split(x_row, 2, axis=-1)
                mask_anchor, mask_other = m_phys_row, m_aux_row
                concat = lambda xa, xo: jnp.concatenate([xa, xo], axis=-1)
            else:
                x_other, x_anchor = jnp.split(x_row, 2, axis=-1)
                mask_anchor, mask_other = m_aux_row, m_phys_row
                concat = lambda xa, xo: jnp.concatenate([xo, xa], axis=-1)

            n_anchor = mask_anchor.sum()

            def _no_move():
                return x_row, jnp.array(0.0)

            def _propose():
                # uniform among anchor-valid clusters
                probs = mask_anchor / n_anchor
                cluster = jax.random.choice(k, a=jnp.arange(mask_anchor.shape[0]), p=probs)
                i = rule.clusters[cluster, 0]
                j = rule.clusters[cluster, 1]

                # If not valid on the other replica, early reject (null move)
                valid_both = mask_other[cluster] > 0

                def _accept():
                    xa = x_anchor
                    xo = x_other
                    xa_p = xa.at[i].set(xa[j]); xa_p = xa_p.at[j].set(xa[i])
                    xo_p = xo.at[i].set(xo[j]); xo_p = xo_p.at[j].set(xo[i])

                    # recompute anchor connectivity after the move
                    # (batchify with [None, :] to reuse the same mask function)
                    m_anchor_prop = _compute_different_clusters_mask(rule.clusters, xa_p[None, :])[0]
                    n_anchor_prop = m_anchor_prop.sum()

                    xp = concat(xa_p, xo_p)
                    log_prob_corr = jnp.log(n_anchor) - jnp.log(n_anchor_prop)
                    return xp, log_prob_corr

                def _reject():
                    return x_row, jnp.array(0.0)

                return jax.lax.cond(valid_both, _accept, _reject)

            return jax.lax.cond(n_anchor > 0, _propose, _no_move)

        return _one_chain(keys, x, mask_phys, mask_aux)

    def __repr__(self):
        side = "phys" if self.anchor_phys else "aux"
        return f"DiagonalExchangeAnchoredRule(anchor={side}, #clusters={len(self.clusters)})"