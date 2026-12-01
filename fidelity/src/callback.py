import jax
import jax.numpy as jnp

import netket as nk
import optax
import flax
import json
import numpy as np
import os, json
from netket.utils import mpi
from src.utils import printr
from netket.utils import struct

import jax.numpy as jnp
import jax
from functools import partial

from netket import jax as nkjax
from netket.vqs import FullSumState
from netket.stats import Stats

# from ..utils import map_parameters
from netket.vqs.mc.common import force_to_grad


@jax.jit
def tree_scalar_mul(tree, scalar):
    return jax.tree_util.tree_map(lambda x: x*scalar, tree)

def r2_error(driver, dw_1, validation=False):
    if validation:
        # generate a new dataset
        driver.state.reset()

        t = driver.t
        op_t = driver.generator(t)

        loss_stats_2, loss_forces_2 = driver.state.expect_and_forces(
            op_t,
        )
    else:
        loss_stats_2 = driver._loss_stats
        loss_forces_2 = driver._loss_forces

    loss_forces_2 = tree_scalar_mul(
        loss_forces_2, driver._loss_grad_factor)  # -iF

    qgt_2 = driver.qgt(driver.state)

    S_dw = qgt_2 @ dw_1
    dwd_S_dw = nk.jax.tree_dot(nk.jax.tree_conj(dw_1), S_dw)

    dwd_F = nk.jax.tree_dot(nk.jax.tree_conj(dw_1), loss_forces_2)
    Fd_dw = nk.jax.tree_dot(nk.jax.tree_conj(loss_forces_2), dw_1)

    return 1 + jnp.real((dwd_S_dw - (dwd_F + Fd_dw))/loss_stats_2.variance)

# r_tr = r2_error(te, te._dw)
# r_val = r2_error(te, te._dw, validation=True)
# r_tr/r_val


def r2_callback(step_nr, log_data, driver, print_info=False):
    if hasattr(driver, "_dw") and driver._dw is not None:
        log_data["r2_tr"] = float(r2_error(driver, driver._dw, validation=False))
        # log_data["r2_val"] = float(r2_error(driver, driver._dw, validation=True)) # too expensive
        log_data["error_norm"] = float(driver.error_norm(driver._dw))
        if print_info:
            print("r2 = ", log_data["r2_tr"])  
            print("error_norm = ", log_data["error_norm"])  
    if hasattr(driver, "dt") and driver.dt is not None:
        log_data["dt"] = float(driver.dt)
        if print_info:
            print("dt = ", log_data["dt"], flush=True)
    return True

def eps_callback(step_nr, log_data, driver):
    if hasattr(driver.state, "_aux_info") and driver.state._aux_info is not None:
        for k, v in driver.state._aux_info.items():
            log_data[k] = v
    return True


def nans_callback(step_nr, log_data, driver):
    state = driver.state
    def _not_nan(x):
        return np.all(~np.isnan(x))
    tree_not_nan = jax.tree_util.tree_map(_not_nan, state.parameters)
    cont =  jax.tree_util.tree_all(tree_not_nan)
    if not cont:
        printr("Found nan parameters:")
        printr(state.parameters)

    if cont and hasattr(driver, "_loss_stats") and driver._loss_stats is not None:
        cont = ~np.isnan(driver._loss_stats.mean)
        if not cont:
            printr("Found nan loss stats", driver._loss_stats)
    
    return cont


def variance_target_callback(target=1e-12):
    def _variance_target_callback(step_nr, log_data, driver):
        if step_nr < 10: # skip first 10
            return True
        variance = float(driver._loss_stats.variance)
        if np.abs(variance) < target:
            printr(f"Reached variance below target: {variance} (<{target})", flush=True)
            return False
        return True
    return _variance_target_callback

def value_target_callback(target=1e-14):
    def _value_target_callback(step_nr, log_data, driver):
        if step_nr < 10: # skip first 10
            return True
        value = float(driver._loss_stats.mean.real)
        if np.abs(value) < target:
            printr(f"Reached value below target: {value} (<{target})", flush=True)
            return False
        return True
    return _value_target_callback

def variable_norm_callback(step_nr, log_data, driver):
    norms = jax.tree_util.tree_map(
        lambda x: jnp.linalg.norm(x), driver.state.variables)
    norms = flax.traverse_util.flatten_dict(norms, sep="/")
    for k, v in norms.items():
        log_data[f"vars_norms_{k}"] = v
    return True

def gradient_norm_callback(step_nr, log_data, driver):
    if hasattr(driver, "_loss_grad") and driver._loss_grad is not None:
        log_data["global_loss_grad"] = float(optax.global_norm(driver._loss_grad))
    if hasattr(driver, "_dp") and driver._dp is not None:
        log_data["global_dp"] = float(optax.global_norm(driver._dp))
    return True

def grad_norms_callback(step_nr, log_data, driver):
    
    if hasattr(driver, "_dp") and driver._dp is not None:
        dw = driver._dp
        norms = jax.tree_util.tree_map(
            lambda x: jnp.linalg.norm(x), dw)
        norms = flax.traverse_util.flatten_dict(norms, sep="/")
        for k, v in norms.items():
            log_data[f"dp_norms_{k}"] = v
            
    if hasattr(driver, "_loss_grad") and driver._loss_grad is not None:
        dw = driver._loss_grad
        norms = jax.tree_util.tree_map(
            lambda x: jnp.linalg.norm(x), dw)
        norms = flax.traverse_util.flatten_dict(norms, sep="/")
        for k, v in norms.items():
            log_data[f"grad_norms_{k}"] = v
    return True


import jax
import numpy as np
import jax.numpy as jnp


class IterationOverlap:
    def __init__(self, vstate):
        if hasattr(vstate, "sampler"):
            self.prev_samples = jnp.array(vstate.samples)
        
        
    def __call__(self, step_nr, log_data, driver):
        state = driver.state
        if not hasattr(state, "sampler"):
            return True
        # n_chains, n_per_chain, 
        samples = state.samples
        
        # take last per chain
        overlap = count_overlap(samples, self.prev_samples)
        log_data["overlap_mean"] = float(overlap)
        self.prev_samples = samples
        return True
        
@jax.jit
def count_overlap(samples, prev_samples):
    samples = samples[...,-1,:]
    prev_samples = prev_samples[...,-1,:]
    if samples.shape != prev_samples.shape:
        return jnp.nan
    same = jnp.all(samples == prev_samples, axis=-1)
    return jnp.mean(same)


