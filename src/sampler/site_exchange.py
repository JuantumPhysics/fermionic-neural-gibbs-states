# FermionSiteExchangeRule: propose all valid per-site exchanges across spin channels
# (includes single-fermion hops, doublon moves, and spin swaps). Uniform over valid
# (cluster, pattern) proposals with proper Metropolis-Hastings log-prob correction.

from __future__ import annotations

from functools import partial
import math
import numpy as np
import jax
import jax.numpy as jnp

from netket.sampler import MetropolisSampler
from netket.sampler.rules import MetropolisRule
from netket.graph import AbstractGraph
from netket.hilbert import SpinOrbitalFermions
from netket.jax.sharding import sharding_decorator
from ._compat import compute_clusters
from netket.utils import struct


# ---------- small helpers (no global dtype forcing) ----------

def ints_to_binary(arr: np.ndarray, num_bits: int, *, dtype=bool) -> np.ndarray:
    """
    Convert integers to (N, num_bits) binary (MSB first). Returns numpy array.
    We keep it numpy here (constant), then jnp.asarray() when storing in the rule.
    """
    arr = np.asarray(arr, dtype=int)
    bit_positions = np.arange(num_bits - 1, -1, -1, dtype=int)
    bits = ((arr[:, None] >> bit_positions[None, :]) & 1)
    return bits.astype(bool if (dtype is bool or dtype is np.bool_) else dtype)


def _compute_exchangable_mask(
    clusters: jax.Array,           # (n_clusters, 2) int
    x: jax.Array,                  # (..., n_spin * n_orbitals)
    binary_encode: jax.Array,      # (n_exchanges, n_spin) bool
    n_orbitals: int,
) -> jax.Array:
    """
    For each sample in x (if batched) return a boolean mask of shape
    (n_clusters, n_exchanges) telling which (cluster, pattern) are valid.

    Valid means: for every spin-channel bit that is 1 in 'pattern', the two
    sites (i,j) differ occupancy on that channel (so swapping changes state).
    The all-zero pattern is excluded.
    """
    # Vectorize over batch
    if x.ndim > 1:
        return jax.vmap(
            _compute_exchangable_mask,
            in_axes=(None, 0, None, None),
            out_axes=0,
        )(clusters, x, binary_encode, n_orbitals)

    n_spin = x.size // n_orbitals
    # reshape view, do not cast x
    x_spin = x.reshape(n_spin, n_orbitals)          # (n_spin, n_orbitals)

    def valid_for_cluster(c: jax.Array) -> jax.Array:
        i, j = c  # ints
        xi = x_spin[:, i]                           # (n_spin,)
        xj = x_spin[:, j]                           # (n_spin,)
        differ = (xi != xj)                         # local bool mask
        bits_mask = (binary_encode != 0)            # (n_exchanges, n_spin) bool

        # valid if for all set bits, xi != xj; also exclude all-zero pattern
        valid = jnp.all(jnp.logical_or(~bits_mask, differ), axis=-1) & jnp.any(bits_mask, axis=-1)
        return valid  # (n_exchanges,)

    # vectorize over clusters
    return jax.vmap(valid_for_cluster, in_axes=(0,), out_axes=0)(clusters)


# ---------- the Rule ----------

class FermionSiteExchangeRule(MetropolisRule):
    """
    Proposes uniform moves over all VALID pairs-of-sites (i,j) and all VALID
    spin-channel exchange patterns (2**n_spin minus the all-zero pattern).
    Works for any number of spin subsectors.

    - Does NOT cast the state x; only builds local boolean masks.
    - Proper Hastings correction using forward/backward valid counts.
    """
    clusters: jax.Array             # (n_clusters, 2) int32
    _binary_encode: jax.Array       # (2**n_spin, n_spin) bool
    _n_orbitals: int = struct.field(pytree_node=False)
    _n_spin: int = struct.field(pytree_node=False)

    def __init__(
        self,
        hilbert: SpinOrbitalFermions,
        *,
        graph: AbstractGraph,
        d_max: int = 1,
    ):
        assert graph is not None, "Please provide the physical graph."
        assert hilbert.n_orbitals == graph.n_nodes, "Graph nodes must equal hilbert.n_orbitals."

        clusters = compute_clusters(graph, d_max)  # (n_clusters, 2)
        n_orbitals = hilbert.n_orbitals

        # try official attribute, fall back to ratio
        n_spin = getattr(hilbert, "n_spin_subsectors", None)
        if n_spin is None:
            n_spin = hilbert.size // n_orbitals

        # build binary patterns once (exclude nothing here; mask excludes all-zero)
        be_np = ints_to_binary(np.arange(2**n_spin), num_bits=n_spin, dtype=bool)
        
        self.clusters = jnp.array(clusters)
        self._binary_encode = jnp.array(be_np, dtype=jnp.bool_)
        self._n_orbitals = int(n_orbitals)
        self._n_spin = int(n_spin)
        super().__init__()

    def transition(self, sampler, machine, parameters, state, key, x):
        """
        x: (batch, n_spin * n_orbitals)
        returns: (x_proposed, log_prob_corr)
        """
        n_chains = x.shape[0]
        n_clusters = self.clusters.shape[0]
        n_exchanges = self._binary_encode.shape[0]

        # valid proposals per chain
        valid = _compute_exchangable_mask(self.clusters, x, self._binary_encode, self._n_orbitals)
        # shape: (n_chains, n_clusters, n_exchanges)

        keys = jnp.asarray(jax.random.split(key, n_chains))

        @jax.vmap
        def _update_one(key, x_row, valid_row):
            # valid_row: (n_clusters, n_exchanges) bool
            flat_valid = valid_row.reshape(-1)
            logits = jnp.where(flat_valid, 0.0, -jnp.inf)
            n_conn = jnp.sum(valid_row)  # int

            def no_move():
                return x_row, -jnp.inf

            def do_move():
                flat_idx = jax.random.categorical(key, logits)
                cluster_idx = flat_idx // n_exchanges
                exchange_idx = flat_idx % n_exchanges

                i, j = self.clusters[cluster_idx]        # ints
                bits = (self._binary_encode[exchange_idx] != 0)  # (n_spin,) bool

                n_spin = self._n_spin
                n_orb = self._n_orbitals

                xp = x_row.reshape(n_spin, n_orb)
                xi, xj = xp[:, i], xp[:, j]

                # conditional swap per spin-channel, preserving dtype
                xpi = jnp.where(bits, xj, xi)
                xpj = jnp.where(bits, xi, xj)
                xp = xp.at[:, i].set(xpi).at[:, j].set(xpj).reshape(-1)

                # backward connectivity for Hastings correction
                valid_back = _compute_exchangable_mask(self.clusters, xp, self._binary_encode, n_orb)
                n_conn_back = jnp.sum(valid_back)

                # log(n_conn / n_conn_back)
                log_prob_corr = jnp.log(n_conn) - jnp.log(n_conn_back)
                return xp, log_prob_corr

            return jax.lax.cond(n_conn == 0, no_move, do_move)

        return _update_one(keys, x, valid)

    def __repr__(self):
        return f"FermionSiteExchangeRule(#clusters={int(self.clusters.shape[0])}, n_spin={self._n_spin})"


# ---------- convenient constructor ----------

def MetropolisFermionSiteExchange(
    hilbert: SpinOrbitalFermions,
    *,
    graph: AbstractGraph,
    d_max: int = 1,
    dtype=None,
    **kwargs,
) -> MetropolisSampler:
    """
    Replaces standard hop/exchange with the “all per-site exchanges” rule.
    We do NOT force a sampler dtype; pass one if you want it.
    """
    rule = FermionSiteExchangeRule(hilbert, graph=graph, d_max=d_max)
    return MetropolisSampler(hilbert, rule, dtype=dtype, **kwargs)