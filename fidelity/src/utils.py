from typing import Optional
from netket.stats import Stats

from netket.driver import AbstractVariationalDriver
from netket.callbacks import ConvergenceStopping
import numpy as np
from netket.optimizer import (
    identity_preconditioner,
    PreconditionerT,
)
from netket.utils import mpi
import copy
from typing import Any

from dataclasses import dataclass
import os, sys, json, numbers

import netket as nk
import jax
from functools import partial
import flax
import netket.jax as nkjax
import jax.numpy as jnp

@jax.jit
def map_parameters(source, target):
    g = jax.tree.map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        source,
        target,
    )
    return g

@jax.jit
def safe_log(x):
    is_nonzero = x != 0
    x = x.astype(nkjax.dtype_complex(x.dtype))
    x_safe = x + (~is_nonzero) # just add 1 of necessary
    log_x = jnp.log(x_safe)
    return jnp.where(is_nonzero, log_x, -jnp.inf)

@partial(jax.jit, static_argnames=("axis", "keepdims"))
def mpi_logsumexp_jax(a, axis=None, keepdims=False):
    """ Compute Log[Sum[Exp[a]]]"""
    # subtract logmax for better numerical stability
    a_max = mpi.mpi_max_jax(jnp.max(a.real, axis=axis, keepdims=True))[0]
    a_max = jax.lax.stop_gradient(a_max)
    a_shift = a - a_max
    exp_a = jnp.exp(a_shift)
    exp_a_sum = mpi.mpi_sum_jax(jnp.sum(exp_a, axis=axis, keepdims=True))[0]
    log_sum = safe_log(exp_a_sum) + a_max
    if not keepdims:
        log_sum = log_sum.squeeze(axis=axis)
    return log_sum

@partial(jax.jit, static_argnames=("axis", "keepdims"))
def mpi_logmeanexp_jax(a, axis=None, keepdims=False):
    """ Compute Log[Mean[Exp[a]]]"""
    # subtract logmax for better numerical stability
    a_max = mpi.mpi_max_jax(jnp.max(a.real, axis=axis, keepdims=True))[0]
    a_max = jax.lax.stop_gradient(a_max)
    a_shift = a - a_max
    exp_a = jnp.exp(a_shift)
    exp_a_mean = mpi.mpi_mean_jax(jnp.mean(exp_a, axis=axis, keepdims=True))[0]
    log_mean = safe_log(exp_a_mean) + a_max
    if not keepdims:
        log_mean = log_mean.squeeze(axis=axis)
    return log_mean

class TrackBestModel:
    def __init__(self, monitor: str='mean', upper_value: bool = False, absolute_value: bool = False):    
        self.monitor = monitor
        self.best_loss_value = np.inf
        self.best_loss_sigma = np.inf
        self.best_loss_stats = None
        self.best_vars = None
        self.best_step = 0
        # whether to always take x + sigma as the actual value
        self._upper_value = upper_value
        # for specifically observables that must go to 0 (like infidelity)
        self._absolute_value = absolute_value

    def __call__(self, step, log_data, driver):
        loss_value = np.real(getattr(log_data[driver._loss_name], self.monitor))
        # below start step we always keep the last model, after only if it improves
        loss_stats = log_data[driver._loss_name]
        
        lv = loss_value
        if self._absolute_value:
            lv = np.abs(lv)
            
        if (self._upper_value and loss_stats.error_of_mean is not None
                and self.best_loss_sigma is not None):
            condition = lv + loss_stats.error_of_mean < self.best_loss_value + self.best_loss_sigma
        else:
            condition = lv < self.best_loss_value
            
        if condition:
            # Keep the comparison score, which may be the absolute loss.
            # The original signed statistic remains available in best_loss_stats.
            self.best_loss_value = lv
            self.best_loss_stats = loss_stats
            self.best_loss_sigma = loss_stats.error_of_mean
            self.best_vars = flax.core.copy(driver.state.variables)
            self.best_step = step
        return True
    
    def get_best_step(self):
        return self.best_step, self.best_loss_stats, self.best_vars

@dataclass
class CheckPoint:
    """This class will be used to store properties during the optimization.
    We will use it to backtrack when a given update was a bad one.
    """

    loss_stats: Stats
    variables: Any
    optimizer_state: Any
    old_updates: Any = None
    old_second_moment: Any = None

    def __init__(self, loss_stats, vstate, optimizer_state, minsr=None):
        # make deepcopies to be certain
        # this should be VERY cheap to do, since it's the inner loop, so verify this
        # otherwise, we should store things ourselves:
        # - variables
        # - samples of the sampler
        self.loss_stats = loss_stats
        self.variables = flax.core.copy(vstate.variables)
        self.optimizer_state = copy.deepcopy(optimizer_state)
        if minsr is not None:
            if minsr._old_updates is not None:
                self.old_updates = copy.deepcopy(minsr._old_updates)
            if minsr._old_second_moment is not None:
                self.old_second_moment = copy.deepcopy(minsr._old_second_moment)

    def reset_state(self, state, n_hot=1, min_sr=None):
        # we might want to resample to avoid using the same bad samples from before
        state.variables = self.variables
        if hasattr(state, "samples"):
            for _ in range(n_hot):
                state.reset()
                state.samples
        if min_sr is not None:
            min_sr._old_updates = self.old_updates
            min_sr._old_second_moment = self.old_second_moment
        return state
    
    def update_stats(self, new_stats):
        self.loss_stats = new_stats

@partial(jax.jit, static_argnums=(3,))
def add_noise_to_param_dict(key, d, stddev=1e-5, incl_imag=True):
    leaves, tree_def = jax.tree_util.tree_flatten(d)
    n_leaves = len(leaves)
    keys = jax.random.split(key, n_leaves)
    key_tree = jax.tree_util.tree_unflatten(tree_def, keys)
    def _randomize_leaf(k, x):
        kr, ki = jax.random.split(k, 2)
        x += (stddev*jax.random.normal(kr, shape=x.shape)).astype(x.dtype)
        if nk.jax.is_complex_dtype(x.dtype):
            x += (1j*stddev*jax.random.normal(kr, shape=x.shape)).astype(x.dtype)
        return x
    return jax.tree.map(_randomize_leaf, key_tree, d)
    

def copy_variational_state(vs, n_hot=0, copy_samples=True, copy_variables=True, **kwargs):
    # warning: does not use the initial sampler state values
    apply_fun = kwargs.get("apply_fun", None)
    init_fun = kwargs.get("init_fun", None)
    variables = kwargs.get("variables", None)
    sampler_seed = kwargs.get("sampler_seed", None)
    # model = vs.model
    # apply = model.apply if apply_fun is None else apply_fun
    # init = model.init if init_fun is None else init_fun
    apply = vs._apply_fun if apply_fun is None else apply_fun
    init = vs._init_fun if init_fun is None else init_fun
    if copy_variables:
        variables = flax.core.copy(vs.variables)
    if isinstance(vs, nk.vqs.MCState) or hasattr(vs, "samples"):
        n_samples = kwargs.get("n_samples", vs.n_samples)
        copy_vs = nk.vqs.MCState(
            vs.sampler,
            apply_fun=apply,
            init_fun=init,
            n_samples=n_samples,
            # model=model,
            chunk_size=vs.chunk_size,
            n_discard_per_chain=vs.n_discard_per_chain,
            variables=variables,
            **({"sampler_seed": sampler_seed} if sampler_seed is not None else {}),
        )
        if variables is None:
            copy_vs.parameters = flax.core.copy(vs.parameters)
        vs.samples
        copy_vs.samples
        if copy_samples and hasattr(vs.sampler_state, "σ") and n_samples == vs.n_samples:
            copy_vs.sampler_state = copy_vs.sampler_state.replace(σ=vs.sampler_state.σ)            
        for _ in range(n_hot):
            copy_vs.reset()
            copy_vs.samples
        return copy_vs
    elif isinstance(vs, nk.vqs.FullSumState) or hasattr(vs, "_all_states"):
        copy_vs = nk.vqs.FullSumState(
            vs.hilbert, 
            apply_fun=apply,
            init_fun=init,
            variables=variables,
            # model=model,
        )
        if variables is None:
            copy_vs.parameters = flax.core.copy(vs.parameters)
        return copy_vs
    else:
        raise NotImplementedError(f"cannot copy this kind of state {type(vs)}")
    

def default_inner_callback(*args):
    return True


def to_tuple(maybe_iterable):
    """
    to_tuple(maybe_iterable)

    Ensure the result is iterable. If the input is not iterable, it is wrapped into a tuple.
    """
    if hasattr(maybe_iterable, "__iter__"):
        surely_iterable = tuple(maybe_iterable)
    else:
        surely_iterable = (maybe_iterable,)

    return surely_iterable

def to_list(maybe_iterable):
    """
    to_list(maybe_iterable)

    Ensure the result is iterable. If the input is not iterable, it is wrapped into a list.
    """
    if maybe_iterable is None:
        surely_iterable = []
    elif hasattr(maybe_iterable, "__iter__"):
        surely_iterable = list(maybe_iterable)
    else:
        surely_iterable = [maybe_iterable]

    return surely_iterable

def is_root_node():
    return jax.process_index() == 0
    
def printr(*args, **kwargs):
    is_root = is_root_node()
    if is_root:
        print(*args, **kwargs)
        
        

def timer_to_dict(timer, _root=True):
    d = {}
    if _root:
        d["total_overview"] = str(timer)
    for k, v in timer.sub_timers.items():
        if len(v.sub_timers) == 0:
            v = v.total
        else:
            v = timer_to_dict(v, _root=False)
        d[k] = v
    return d

def timer_to_json(timer, path, indent=4):
    printr("Outputting timer dict to:", path, flush=True)
    if is_root_node():
        dir_name = os.path.dirname(path)
        if dir_name != "":
            os.makedirs(dir_name, exist_ok=True)
        timer_dict = timer_to_dict(timer)
        with open(path, "w") as f:
            json.dump(timer_dict, f, indent=indent)
            
def mcstate_long_chain_burn_in(vstate, n_burn_in=4):
    """Run one longer warmup sample, then clear the cache.

    The caller checks that this is a sampled state. Do not probe the samples
    property here: accessing it can itself draw a batch.
    """
    if n_burn_in > 0:
        vstate.sample(chain_length=vstate.chain_length * n_burn_in)
        vstate.reset()
    return vstate


def mcstate_burn_in(vstate, n_burn_in=4):
    if not hasattr(vstate, "samples"):
        return vstate
    # vstate.sample(
    #     n_samples=vstate.n_samples*n_burn_in,
    # )
    # vstate.reset()
    for _ in range(n_burn_in):
        vstate.samples
        vstate.reset()
    return vstate

def verbose_wrap(fn, name="fn", wait=True):
    def _wrapped(*args, **kwargs):
        print("Calling function = ", name, flush=True)
        if wait:
            args = jax.block_until_ready(args)
            kwargs = jax.block_until_ready(kwargs)
        out = fn(*args, **kwargs)
        if wait:
            out = jax.block_until_ready(out)
        print("Ending function = ", name, flush=True)
        return out
    return _wrapped

def clean_dict(obj, memo=None, path="root", verbose=False):
    if memo is None:
        memo = set()
    
    # Only memoize containers to avoid issues with unhashable or simple types
    if isinstance(obj, (dict, list, tuple)):
        obj_id = id(obj)
        if obj_id in memo:
            if verbose:
                print(f"\n[DEBUG] Circular reference detected at: {path} (type: {type(obj).__name__})", flush=True)
            # TRUE CIRCULAR REFERENCE (appearing in its own parent chain)
            return f"<CIRCULAR REFERENCE: {path}>"
        # Create a new memo for this branch to allow shared IDs in siblings
        memo = memo | {obj_id}
    
    if isinstance(obj, dict):
        return {k: clean_dict(v, memo, f"{path}['{k}']", verbose=verbose) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [clean_dict(v, memo, f"{path}[{i}]", verbose=verbose) for i, v in enumerate(obj)]
    elif hasattr(obj, "to_dict"):
        return clean_dict(obj.to_dict(), memo, f"{path}.to_dict()", verbose=verbose)
    elif hasattr(obj, "to_json"):
        return clean_dict(obj.to_json(), memo, f"{path}.to_json()", verbose=verbose)


    elif isinstance(obj, (np.ndarray, jax.Array)):
        if obj.shape == ():
            return obj.item()
        return obj
    elif isinstance(obj, (complex, np.complex64, np.complex128)):
        return {"real": obj.real, "imag": obj.imag}
    elif isinstance(obj, (np.generic, numbers.Number, str, bool)) or obj is None:
        return obj
    elif hasattr(obj, "__array__"):
        return clean_dict(np.asarray(obj), memo, f"np.asarray({path})")
    else:
        try:
            return float(obj)
        except:
            return str(obj)

def sanitize_for_json(obj, memo=None, verbose=False):
    if memo is None:
        memo = set()
    
    obj_id = id(obj)
    
    # Only detect recursion if the object is already in the current branch's memo
    if obj_id in memo:
        if verbose:
            print(f"\n[DEBUG] sanitize_for_json recursion detected for {type(obj).__name__}", flush=True)
        return f"<RECURSION DETECTED: {type(obj).__name__}>"
    
    # We only add containers to the memo to track circular references
    if isinstance(obj, (dict, list, tuple)) or hasattr(obj, "to_dict"):
        # We MUST create a new memo for each branch to allow SHARED objects 
        # (same ID in different branches) while still catching TRUE cycles.
        memo = memo | {obj_id}

    if hasattr(obj, "to_dict"):
        return sanitize_for_json(obj.to_dict(), memo, verbose=verbose)
    
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v, memo, verbose=verbose) for k, v in obj.items()}
    
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v, memo, verbose=verbose) for v in obj]


    # Handle Complex
    if isinstance(obj, (np.complex128, np.complex64, complex)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    
    # Handle JAX/NumPy Arrays
    if hasattr(obj, "__array__"):
        arr = np.asarray(obj)
        if arr.ndim == 0:
            return arr.item()
        return arr.tolist()
    
    # Handle NumPy scalars
    if isinstance(obj, (np.generic, np.number)):
        return obj.item()

    return obj
