import jax
import jax.numpy as jnp

import netket as nk
import optax
import flax
import json
import numpy as np
import os, json
from netket.utils import mpi
from src.utils import printr, is_root_node
from netket.utils import struct

import jax.numpy as jnp
import jax
from functools import partial

from netket import jax as nkjax
from netket.vqs import FullSumState
from netket.stats import Stats

from jax.scipy.sparse.linalg import cg
from netket.optimizer.qgt.qgt_jacobian import QGTJacobian_DefaultConstructor


# from ..utils import map_parameters
from netket.vqs.mc.common import force_to_grad

class StoreGradientBiasCallback:
    def __init__(self, max=-1, min=-4, step=1, base=10.0, hilbert=None):
        num = int((max - min)/step) + 1
        self.cutoffs = np.logspace(max, min, num=num, endpoint=True, base=base)
        if hilbert is not None and hilbert.is_indexable:    
            self.cutoffs = np.array(list(self.cutoffs) + [1/hilbert.n_states])
        
    def __call__(self, step_nr, log_data, driver):
        vs = driver.state
        if not isinstance(vs, nk.vqs.FullSumState):
            return True
        
        psi = driver.state
        phi = driver.target
        O = driver.O
        
        pdf = vs.probability_distribution()
        pdf = pdf.ravel()
        
        true_grad = compute_fidelity_gradient_bias(psi, phi, O=O, use_sr=False)
        log_data[f"insight_true_grad"] = float(tree_norm(true_grad))
        true_sr_grad = compute_fidelity_gradient_bias(psi, phi, O=O, use_sr=True, diag_shift=1e-6)
        log_data[f"insight_true_sr_grad"] = float(tree_norm(true_sr_grad))
        
        for cutoff in self.cutoffs:
            p_cutoff = get_p_cutoff_value(pdf, cutoff)

            est_grad = compute_fidelity_gradient_bias(psi, phi, O=O, p_cutoff=p_cutoff, use_sr=False)
            diff_norm = estimate_difference(true_grad, est_grad)

            est_sr_grad = compute_fidelity_gradient_bias(psi, phi, O=O, p_cutoff=p_cutoff, use_sr=True, diag_shift=1e-6)
            diff_sr_norm = estimate_difference(true_sr_grad, est_sr_grad)

            l_cutoff = np.log10(cutoff)
            l_p_cutoff = np.log10(p_cutoff)
            ncut = jnp.sum(pdf < p_cutoff) / pdf.size
            
            log_data[f"insight_lpcutoff_{l_cutoff:.5f}"] = float(l_p_cutoff)
            # log_data[f"insight_cutoff_{l_cutoff:.5f}"] = float(p_cutoff)
            log_data[f"insight_ncut_{l_cutoff:.5f}"] = float(ncut)
            
            log_data[f"insight_est_grad_{l_cutoff:.5f}"] = float(tree_norm(est_grad))
            log_data[f"insight_bias_grad_{l_cutoff:.5f}"] = float(diff_norm)

            log_data[f"insight_est_sr_grad_{l_cutoff:.5f}"] = float(tree_norm(est_sr_grad))
            log_data[f"insight_bias_sr_grad_{l_cutoff:.5f}"] = float(diff_sr_norm)
        
        return True

@jax.jit
def tree_norm(tree):
    flat = jax.flatten_util.ravel_pytree(tree)[0]
    return jnp.linalg.norm(flat)

@jax.jit
def estimate_difference(true_grad, est_grad):
    diff = jax.tree.map(lambda x, y: x - y, true_grad, est_grad)
    return tree_norm(diff)
        
@jax.jit
def get_p_cutoff_value(pdf, cutoff):
    """
        Get the pdf value for which we reach a certain cutoff in cumulative probability
    """
    pdf /= jnp.sum(pdf)
    pdf = jnp.sort(pdf).ravel()
    cpdf = jnp.cumsum(pdf)
    idx = jnp.searchsorted(cpdf, cutoff)
    p_cutoff = pdf[idx]
    return p_cutoff    
        
def compute_fidelity_gradient_bias(psi, phi, O=None, p_cutoff=0.0, use_sr=False, diag_shift=1e-6, solver=None):
    Ustate_t = phi.to_array(normalize=True) # NOW NORMALIZED!
    
    if O is not None:
        from .fidelity.exact import sparsify
        U_sp = sparsify(O)
        Ustate_t = U_sp @ Ustate_t
        
    I_stats, I_grad = _infidelity_custom_cutoff(
        psi._apply_fun,
        psi.parameters,
        psi.model_state,
        psi._all_states,
        Ustate_t,
        p_cutoff,
    )
    # I_grad = jax.tree.map(lambda x: x.block_until_ready(), I_grad)
    
    if use_sr:
        qgt = construct_qgt_with_cutoff(psi, p_cutoff=p_cutoff, diag_shift=diag_shift)  
        if solver is None:
            solver = cg
        I_grad = qgt.solve(cg, I_grad)
            
    return I_grad

def construct_qgt_with_cutoff(psi, *, p_cutoff, diag_shift):
    pdf = psi.probability_distribution()
    pdf = pdf / jnp.sum(pdf)
    pdf = jnp.where(pdf < p_cutoff, 0.0, pdf)
    # renormalize again
    pdf = pdf / jnp.sum(pdf)
    qgt = QGTJacobian_DefaultConstructor(
        psi._apply_fun,
        psi.parameters,
        psi.model_state,
        psi._all_states,
        pdf=pdf,
        dense=True,
        holomorphic=False,
        diag_shift=diag_shift,
        chunk_size=psi.chunk_size,
    )
    return qgt


@partial(jax.jit, static_argnames=("afun",))
def _infidelity_custom_cutoff(
    afun,
    params,
    model_state,
    sigma,
    Ustate_t,
    p_cutoff,
):
    def expect_fun(params):
        state = jnp.exp(afun({"params": params, **model_state}, sigma))
        pdf = jnp.abs(state) ** 2
        pdf /= jnp.sum(pdf) # normalize
        
        mask = jax.lax.stop_gradient(pdf > p_cutoff)
        state_masked = state * mask
        state_masked /= jnp.linalg.norm(state_masked)
        
        F1 = jnp.vdot(state_masked, Ustate_t)
        F2 = jnp.vdot(Ustate_t, state)
        return F1 * F2

    F, F_vjp_fun = nkjax.vjp(expect_fun, params, conjugate=True)

    F_grad = F_vjp_fun(jnp.ones_like(F))[0]
    F_grad = jax.tree_util.tree_map(lambda x: mpi.mpi_mean_jax(x)[0], F_grad)
    I_grad = jax.tree_util.tree_map(lambda x: -x, F_grad)
    I_stats = Stats(mean=1 - F, error_of_mean=0.0, variance=0.0)
    
    I_grad = force_to_grad(I_grad, params)
    return I_stats, I_grad