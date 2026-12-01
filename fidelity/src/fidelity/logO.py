import jax
import jax.numpy as jnp
import netket.jax as nkjax
from netket.vqs.mc.common import (
    get_local_kernel_arguments,
)
from netket.operator import (
    DiscreteJaxOperator, 
    ContinuousOperator
)
from ..utils import safe_log

def get_local_logO_kernel_args(O):
    if O is None:
        return None # no arguments here
    elif isinstance(O, DiscreteJaxOperator):
        return O
    elif isinstance(O, ContinuousOperator):
        return O._pack_arguments()
    else:
        raise NotImplementedError(
            f"Local logO kernel arguments not implemented for operator type {type(O)}"
        )

def get_local_logO_kernel(O):
    """ Computes log [O Psi](x). """
    if O is None:
        return no_O_kernel_chunked
    elif isinstance(O, DiscreteJaxOperator):
        return discrete_local_logO_kernel_chunked
    elif isinstance(O, ContinuousOperator):
        return nkjax.HashablePartial(continuous_local_logO_kernel_chunked, O._expect_kernel)
    else:
        raise NotImplementedError(
            f"Local logO kernel not implemented for operator type {type(O)}"
        )
    
def apply_fun_kernel_chunked(apply_fun, variables, x, *, chunk_size=None):
    if x.ndim >= 3:
        x = jax.lax.collapse(x, 0, 2)
    apply_conn = nkjax.apply_chunked(
        apply_fun, in_axes=(None, 0), chunk_size=chunk_size
    )
    return apply_conn(variables, x)

def no_O_kernel_chunked(apply_fun, variables, x, _O, *, chunk_size=None):
    return apply_fun_kernel_chunked(apply_fun, variables, x, chunk_size=chunk_size)


def discrete_local_logO_kernel_chunked(apply_fun, variables, x, O, *, chunk_size=None):
    """ this is the discrete logO kernel, which is used for the local fidelity estimator """
    if x.ndim >= 3:
        x = jax.lax.collapse(x, 0, 2)
    xp, mels = O.get_conn_padded(x)
    assert xp.shape[-1] == x.shape[-1]
    assert xp.shape[:-2] == x.shape[:-1]
    assert mels.shape == xp.shape[:-1]
    # this part makes the chunking more consistent, and will allow larger values for the backward pass
    xp = xp.reshape(-1, xp.shape[-1])
    lv_xp = apply_fun_kernel_chunked(apply_fun, variables, xp, chunk_size=chunk_size).reshape(*mels.shape)
    lv_x = nkjax.logsumexp_cplx(lv_xp, b=mels, axis=-1) # over connected elements
    return lv_x

def continuous_local_logO_kernel_chunked(O_expect_kernel, logpsi, variables, x, O_args, *, chunk_size=None):
    """ Not the most stable implementation, but it works for now."""
    if x.ndim >= 3:
        x = jax.lax.collapse(x, 0, 2)
    def _kernel_x(x):
        return O_expect_kernel(logpsi, variables, x, O_args)
    local_op = nkjax.apply_chunked(_kernel_x, in_axes=0, chunk_size=chunk_size)(x)
    log_Oloc = safe_log(local_op)
    # need to remove the denominator
    logpsi_x = apply_fun_kernel_chunked(logpsi, variables, x, chunk_size=chunk_size)
    return log_Oloc + logpsi_x