import jax
import jax.numpy as jnp
import netket.jax as nkjax
import jax.scipy as jsp
from functools import partial
from netket.utils.types import Array
from netket.operator import AbstractOperator


def _get_conn_padded_1d(op, x):
    assert x.ndim == 1, f"Expected 1D configuration, got shape={x.shape}"
    xp, mels = op.get_conn_padded(x[None, :])
    assert xp.ndim == 3 and xp.shape[0] == 1, f"Expected xp shape (1, max_conn, n_sites), got {xp.shape}"
    assert mels.ndim == 2 and mels.shape[0] == 1, f"Expected mels shape (1, max_conn), got {mels.shape}"
    return xp[0], mels[0]


@jax.jit
def ess_from_weights(w):
    s1_sq = jnp.mean(w, axis=0) ** 2
    s2 = jnp.mean(w**2, axis=0)
    # Return normalized ESS in [0, 1]
    return (s1_sq / (s2 + jnp.finfo(w.dtype).eps)).squeeze()


@jax.jit
def ess_from_weights_var(w):
    # sum over the sample axis

    s1_sq = jnp.mean(w, axis=0) ** 2
    s2 = jnp.mean(w**2, axis=0)
    # jax.debug.print("w {} s1_sq {} s2 {}",w, s1_sq, s2 )
    return ((s1_sq / (s2 - s1_sq + jnp.finfo(w.dtype).eps))).squeeze()


@partial(jax.jit, static_argnames=("apply_fn", "chunk_size", "diagonal_mels"))
def blurred_sample_ising(
    x: Array,
    key,
    params,
    q: float,
    apply_fn,
    op: AbstractOperator,
    chunk_size,
    diagonal_mels: bool = True,
):
    r"""One-step "bridge" proposal with importance weights.

    For each input configuration ``x[i]``, this kernel constructs a simple mixture proposal:

    - with probability ``q`` it keeps the configuration unchanged;
    - with probability ``1-q`` it proposes a *single* random connected configuration sampled
      uniformly from ``op.get_conn_padded(x[i])``.
    - Assumes only diagonal elements appear as first entry to conn-padded (TFIM)

    The returned scalar weight ``w_bridge`` corrects expectations from this mixture proposal to
    the target density :math:`p(\sigma) \propto |\psi(\sigma)|^2` (computed from
    ``apply_fn({'params': params}, ·).real``).

    Parameters
    ----------
    x:
        Array of shape ``(batch, n_dof)`` (or generally ``(batch, ...)``) containing the input
        configurations.
    key:
        JAX PRNGKey.
    params:
        Parameters passed to ``apply_fn``.
    q:
        Mixture parameter in ``[0, 1]`` controlling the probability of *staying* at the current
        configuration.
    apply_fn:
        Callable such that ``apply_fn({'params': params}, x)`` returns ``log(psi(x))`` (possibly
        complex). Only the real part is used to form :math:`|\psi|^2`.
    op:
        Operator providing ``get_conn_padded`` returning connected configurations and matrix
        elements.
    chunk_size:
        If not ``None``, evaluates the per-sample function with ``nkjax.apply_chunked``.

    Returns
    -------
    x_p:
        Array with the same shape as ``x`` containing the proposed (or unchanged) configurations.
    w_bridge:
        Array of shape ``(batch,)`` with importance weights
        :math:`w = p_{\mathrm{target}}(x_p) / p_{\mathrm{mix}}(x_p)`, where
        :math:`p_{\mathrm{target}}(\sigma) \propto |\psi(\sigma)|^2` and
        :math:`p_{\mathrm{mix}}(\sigma) = q\,p_{\mathrm{target}}(\sigma) + (1-q)\,\frac{1}{n}\sum_j p_{\mathrm{target}}(\sigma_j)`.
    E_loc:
        Local energy estimate for each proposed configuration ``x_p[i]``.
    """
    batch_size = x.shape[0]
    # rng for u1, u2 per configuration
    c = jax.random.uniform(key, shape=(batch_size, 2))

    def get_blurred_sample_and_Eloc(_in):
        _x, rng = _in
        u1, u2 = rng
        _x_shape = _x.shape
        _x = _x.reshape(-1)
        # Connected elements of Hamiltonian
        x_conn, _ = _get_conn_padded_1d(op, _x)
        # NOTE: get_conn_padded(_x) can contain diagonal elements, which correspond to "stay" configuration
        # For Ising, the first element will be diagonal, we therefore only have nconn-1 off-diagonal elements
        n_conn = x_conn.shape[-2] - 1
        idx = jnp.floor(u2 * n_conn).astype(jnp.int32)
        # Only choose from off-diagonal elements
        proposed = x_conn[idx + 1]
        # choose a whether to flip or stay
        x_p = jnp.where(u1 > q, _x, proposed)  # equivalent to u1 < 1-q
        x_p_conn, mels = _get_conn_padded_1d(op, x_p)
        # log |psi| for flipped and all neighbors
        logpsi_stay = apply_fn({"params": params}, x_p)
        logpsi_all = apply_fn({"params": params}, x_p_conn)
        # target density ∝ |psi|^2
        logp_stay = 2.0 * logpsi_stay.real
        logp_all = 2.0 * logpsi_all.real  # (n,)
        # stable mixture weight: (1-q)*p(stay) + (q/n)*sum_j p(all_flipped_j)
        log_term_main = jnp.log1p(-q) + logp_stay
        log_term_flips = (
            jnp.log(q) - jnp.log(n_conn) + jsp.special.logsumexp(logp_all[1:])
        )
        log_w_bridge = jsp.special.logsumexp(jnp.stack([log_term_main, log_term_flips]))
        w_bridge = jnp.exp(logp_stay - log_w_bridge)  # scalar
        # Calculate local energies
        E_loc = jnp.sum(
            mels * jnp.exp(logpsi_all - jnp.expand_dims(logpsi_stay, -1)), axis=-1
        )
        return x_p.reshape(_x_shape), w_bridge, jnp.atleast_1d(E_loc)

    vmapped_get_blurred_sample_and_weight = jax.vmap(
        get_blurred_sample_and_Eloc, in_axes=0
    )
    if chunk_size is None:
        return vmapped_get_blurred_sample_and_weight((x, c))
    else:
        return nkjax.apply_chunked(
            vmapped_get_blurred_sample_and_weight,
            in_axes=0,
            chunk_size=chunk_size,
            axis_0_is_sharded=False,
        )((x, c))


def _apply_fun_chunked(apply_fn, params, x, chunk_size):
    x_shape = x.shape
    x_flat = x.reshape(-1, x_shape[-1])
    apply_conn = nkjax.apply_chunked(apply_fn, in_axes=(None, 0), chunk_size=chunk_size)
    res_flat = apply_conn({"params": params}, x_flat)
    return res_flat.reshape(*x_shape[:-1])

def _get_nconn_chunked(x, op, chunk_size):
    x_shape = x.shape
    x_flat = x.reshape(-1, x_shape[-1])
    
    def _get_nconn(op, s):
        s_conn, mels = op.get_conn_padded(s)
        offdiag = (mels != 0) & ~jnp.all(s_conn == s[:, None, :], axis=-1)
        return jnp.sum(offdiag, axis=-1).astype(mels.real.dtype)
        
    n_conn_flat = nkjax.apply_chunked(_get_nconn, in_axes=(None, 0), chunk_size=chunk_size)(op, x_flat)
    return n_conn_flat.reshape(*x_shape[:-1])


@partial(jax.jit, static_argnames=("apply_fn", "chunk_size"))
def blurred_sample_general(
    x: Array, key, params, q: float, apply_fn, op: AbstractOperator, chunk_size
):
    """One-step bridge: move with probability q, or stay if isolated.

    The weights correct from the proposal distribution to |psi|**2. This
    calculation assumes reciprocal operator connectivity, as for Hermitian
    operators; weight ESS does not include sampling autocorrelation.
    """
    _x_shape = x.shape
    _x = x.reshape(-1, _x_shape[-1])
    batch_size = _x.shape[0]

    key_stay, key_conn = jax.random.split(key, 2)

    # Connected elements of Hamiltonian
    x_conn, mels_orig = op.get_conn_padded(_x)
    n_conn = x_conn.shape[-2]

    # Uniform pdf over non-zero mels only
    nonzero_mask = (mels_orig != 0) & ~jnp.all(x_conn == _x[:, None, :], axis=-1)  # (batch, n_conn)
    n_orig = jnp.sum(nonzero_mask, axis=-1, keepdims=True)
    probs = nonzero_mask / jnp.maximum(n_orig, 1)
    
    # Random choice natively batched
    logits = jnp.where(probs > 0, jnp.log(probs), -jnp.inf)
    idx = jax.random.categorical(key_conn, logits, axis=-1)
    
    batch_idx = jnp.arange(batch_size)
    proposed = x_conn[batch_idx, idx]

    # choose whether to stay or move
    u1 = jax.random.uniform(key_stay, shape=(batch_size,))
    # A state with no off-diagonal neighbor remains in place with probability
    # one. In particular, do not select from an all-minus-infinity categorical.
    x_p = jnp.where((u1[:, None] > q) | (n_orig == 0), _x, proposed)
    x_p_conn, mels = op.get_conn_padded(x_p)

    # Calculate the number of connected elements for all connected elements
    # Evaluated efficiently over flattened array using chunk_size
    n_conn_all = _get_nconn_chunked(x_p_conn, op, chunk_size)

    # log |psi| for flipped and all neighbors chunked efficiently
    logpsi_stay = _apply_fun_chunked(apply_fn, params, x_p, chunk_size)
    logpsi_all = _apply_fun_chunked(apply_fn, params, x_p_conn, chunk_size)

    # target density ∝ |psi|^2
    logp_stay = 2.0 * logpsi_stay.real
    logp_all = 2.0 * logpsi_all.real  # (batch, n_conn)
    offdiag_mask_p = (mels != 0) & ~jnp.all(x_p_conn == x_p[:, None, :], axis=-1)
    logp_all_masked = jnp.where(offdiag_mask_p, logp_all, -jnp.inf)

    # stable mixture weight
    n_current = jnp.sum(offdiag_mask_p, axis=-1)
    # Isolated states receive all their probability from staying, including
    # the attempted move. Avoid 0/0 on padded or isolated connections.
    log_term_main = jnp.where(n_current == 0, logp_stay, jnp.log1p(-q) + logp_stay)
    safe_n_conn_all = jnp.maximum(n_conn_all, 1)
    log_term_flips = jsp.special.logsumexp(logp_all_masked, b=q / safe_n_conn_all, axis=-1)

    log_w_bridge = jsp.special.logsumexp(jnp.stack([log_term_main, log_term_flips], axis=-1), axis=-1)
    w_bridge = jnp.exp(logp_stay - log_w_bridge).real

    # Calculate local energies
    E_loc = jnp.sum(
        mels * jnp.exp(logpsi_all - jnp.expand_dims(logpsi_stay, -1)), axis=-1
    )
    return x_p.reshape(_x_shape), w_bridge, jnp.atleast_1d(E_loc)
