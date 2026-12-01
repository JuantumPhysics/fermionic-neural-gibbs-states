import jax.numpy as jnp
import jax
from functools import partial

from netket import jax as nkjax
from netket.vqs import FullSumState
from netket.stats import Stats

# from ..utils import map_parameters


# computes gradients wrt psi parameters only
def infidelity_and_grad(psi, phi, O=None, O_unitary=False, **kwargs):
    return infidelity(psi, phi, O=O, return_grad=True, O_unitary=O_unitary, **kwargs)

def infidelity(psi, phi, O=None, O_unitary=False, return_grad=False, cache=None, blur=None, minSR=None, **kwargs):
    if blur is not None:
        raise ValueError("Blurring requires a sampled state; it is not supported in full-sum fidelity")
    if minSR is not None:
        raise NotImplementedError(
            "Full-sum fidelity does not implement minSR; use the supported "
            "full-sum SR preconditioner instead."
        )
    if psi.hilbert != phi.hilbert:
        raise TypeError("Hilbert spaces should match")
    if not isinstance(phi, FullSumState):
        raise TypeError("Can only compute infidelity of exact states.")

    if cache is None:
        cache = {}
    Ustate_t = cache.get("Ustate_t", None)
    if Ustate_t is None:
        Ustate_t = phi.to_array(normalize=False)
        if O is not None:
            U_sp = sparsify(O)
            Ustate_t = U_sp @ Ustate_t
        cache["Ustate_t"] = Ustate_t

    out = infidelity_sampling_FullSumState(
        psi._apply_fun,
        psi.parameters,
        psi.model_state,
        psi._all_states,
        Ustate_t,
        return_grad=return_grad,
    )
    if return_grad:
        stats, grad = out
        return stats, grad, cache
    return out


def sparsify(U):
    return U.to_sparse()


@partial(jax.jit, static_argnames=("afun", "return_grad"))
def infidelity_sampling_FullSumState(
    afun,
    params,
    model_state,
    sigma,
    Ustate_t,
    return_grad,
):
        
    def expect_fun(params):
        state = jnp.exp(afun({"params": params, **model_state}, sigma))
        # state = state / jnp.sqrt(jnp.sum(jnp.abs(state) ** 2))
        state /= jnp.linalg.norm(state)
        return jnp.abs(state.T.conj().T @ Ustate_t) ** 2 / (
            Ustate_t.conj().T @ Ustate_t
        )

    if not return_grad:
        F = expect_fun(params)
        return Stats(mean=1 - F, error_of_mean=0.0, variance=0.0)

    F, F_vjp_fun = nkjax.vjp(expect_fun, params, conjugate=True)

    F_grad = F_vjp_fun(jnp.ones_like(F))[0]
    # no longer mpi
    # F_grad = jax.tree_util.tree_map(lambda x: mpi.mpi_mean_jax(x)[0], F_grad)
    I_grad = jax.tree_util.tree_map(lambda x: -x, F_grad)
    I_stats = Stats(mean=1 - F, error_of_mean=0.0, variance=0.0)
    
    # The VJP differentiates the complete normalized overlap, so it already
    # returns a gradient. force_to_grad would double it (that helper converts
    # Monte Carlo forces, not derivatives of an explicit scalar). Roundoff can
    # leave a complex dtype for real parameters, which the real QGT rejects.
    I_grad = jax.tree_util.tree_map(
        lambda g, p: (g if jnp.iscomplexobj(p) else g.real).astype(p.dtype),
        I_grad, params,
    )
    return I_stats, I_grad
