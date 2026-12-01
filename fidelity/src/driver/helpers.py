# Copyright 2021 The NetKet Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import jax
import time
import flax
import jax.numpy as jnp
import netket as nk
import warnings

import os
from os import path as _path

from flax import serialization

from netket.jax.sharding import extract_replicated


class DtThetaGuess:
    def __init__(self, vstate):
        self._vstate = vstate
        self._theta0 = None
        self._dthetadt = None
    
    def reset(self):
        self._theta0 = None
        self._dthetadt = None        
        
    def set_initial_thetas(self, parameters):
        self._theta0 = flax.core.copy(parameters)
        
    def set_final_thetas(self, parameters, dt):
        if self._theta0 is not None:
            self._dthetadt = jax.tree.map(lambda th0, thf: (thf - th0)/dt, self._theta0, parameters)
        
    def guess_thetas(self, parameters, dt):
        if self._dthetadt is None:
            return parameters
        elif jax.tree.structure(parameters) == jax.tree.structure(self._dthetadt):
            return jax.tree.map(lambda th, dthdt: th+dthdt*dt, parameters, self._dthetadt)    
        else:
            return parameters
    
    
from netket.utils import (
    _serialization as serialization_utils,
)

def serialize_dtheta_guess(dtheta_guess):
    out = {
        "dthetadt" : flax.serialization.to_state_dict(
            serialization_utils.remove_prngkeys(dtheta_guess._dthetadt)
        )
    }
    return out

def deserialize_dtheta_guess(dtheta_guess, state_dict):       
    vstate = dtheta_guess._vstate 
    dthetadt = jax.tree_util.tree_map(
        jnp.asarray,
        flax.serialization.from_state_dict(vstate.parameters, state_dict["dthetadt"]),
    )
    if nk.config.netket_experimental_sharding:
        dthetadt = jax.tree_util.tree_map(
            lambda x, y: jax.lax.with_sharding_constraint(jnp.asarray(y), x.sharding),
            vstate.parameters,
            dthetadt,
        )
    dtheta_guess._dthetadt = dthetadt
    return dtheta_guess


flax.serialization.register_serialization_state(
    DtThetaGuess,
    serialize_dtheta_guess,
    deserialize_dtheta_guess,
)

class DynamicsCheckpointer:
    """ NOT A LOGGER< BUT A CALLBACK!
    SPECIFICALLY PRE-OPERATOR IN THE DYNAMICS.
    """
    def __init__(
        self,
        output_prefix: str,
        verbose: bool = True,
    ):
        self.verbose = verbose
        self._filename = os.path.join(output_prefix, "checkpoint_state.chpt")

        dir_name = _path.dirname(self._filename)
        if dir_name != "":
            os.makedirs(dir_name, exist_ok=True)    
             
    @property
    def _is_master_process(self) -> bool:
        """
        Returns whether this logger is the root logger in a distributed setting.
        """
        return jax.process_index() == 0 

    def __call__(self, driver):
        chpt = DynamicsCheckpoint(driver)
        self._flush(chpt)

    def _flush(self, chpt, filename=None):
        binary_data = flax.serialization.to_bytes(chpt)
        if filename is None:
            filename = self._filename
        if self._is_master_process:
            with open(filename, "wb") as outfile:
                if self.verbose:
                    print("Dumping checkpoint to file = ", filename, flush=True)
                outfile.write(binary_data)
            if self.verbose:
                print("Done dumping to file.", flush=True)
                
class DynamicsCheckpoint:
    def __init__(self, driver):
        self.driver = driver
        
    @classmethod
    def load(cls, filename, driver):
        chpt = cls(driver)
        with open(filename, "rb") as f:
            chpt = flax.serialization.from_bytes(chpt, f.read())
        return chpt

def serialize_dynamics_checkpoint(chpt):
    driver = chpt.driver
    vstate = driver.state
    target_state = driver.target_state
    t = float(driver.t)
    
    step_count = int(driver._step_count)
        
    binary_data_vstate = flax.serialization.to_bytes(vstate)
    binary_data_target_state = flax.serialization.to_bytes(target_state)
    state_dict = {
        "t" : t,
        "step_count" : step_count,
        "proj_counter" : int(driver._proj_counter),
        "vstate" : binary_data_vstate,
        "target_state" : binary_data_target_state,
    }
    vstate_sampler = driver.method_kwargs.get("vstate_sampler", None)
    if vstate_sampler is not None:
        binary_data_vstate_sampler = flax.serialization.to_bytes(vstate_sampler)
        state_dict["vstate_sampler"] = binary_data_vstate_sampler

    # NetKet normally serializes the *previous* sampler state while samples are
    # cached, so loading can replay that batch. Dynamics may instead discard
    # the cache before sampling (notably for target_state), requiring both the
    # actual cached batch and the sampler state after it was drawn.
    metadata = {}
    for name, state in (("vstate", vstate), ("target_state", target_state),
                        ("vstate_sampler", vstate_sampler)):
        if state is None or not hasattr(state, "sampler_state"):
            continue
        samples = getattr(state, "_samples", None)
        entry = {"has_cached_samples": samples is not None}
        if samples is not None:
            # Flax cannot convert a global multi-process JAX array directly to
            # NumPy. Every rank participates in gathering the cached batch so
            # the checkpoint retains the complete samples for a restart.
            if isinstance(samples, jax.Array) and not samples.is_fully_addressable:
                from jax.experimental.multihost_utils import process_allgather
                samples = process_allgather(samples, tiled=True)
            entry["samples"] = flax.serialization.to_bytes(samples)
            entry["live_sampler_state"] = flax.serialization.to_bytes(state.sampler_state)
        metadata[name] = entry
    state_dict["sampler_cache"] = metadata

    if driver._dthetadt_est is not None and len(driver._dthetadt_est) > 0:
        print("NUMBER OUT = ", len(driver._dthetadt_est))
        binary_data_dthetadt_est = {str(k):flax.serialization.to_bytes(v) for k, v in driver._dthetadt_est.items()}
        state_dict["dthetadt_est"] = binary_data_dthetadt_est

    return state_dict

def deserialize_dynamics_checkpoint(chpt, state_dict):
    chpt.driver.t = state_dict["t"]
    chpt.driver._step_count = state_dict["step_count"]
    if "proj_counter" in state_dict:
        chpt.driver._proj_counter = int(state_dict["proj_counter"])
    else:
        warnings.warn(
            "Checkpoint lacks the projection counter; the initialized value is "
            "retained and continuation may follow a different schedule.",
            UserWarning,
        )
    chpt.driver.state.variables = jax.tree.map(jax.numpy.array, chpt.driver.state.variables)
    # does sharding for us
    vstate = flax.serialization.from_bytes(
        chpt.driver.state, state_dict["vstate"]
    )
    target_state = flax.serialization.from_bytes(
        chpt.driver.target_state, state_dict["target_state"]
    )
    _update_state(chpt.driver.state, vstate)
    _update_state(chpt.driver.target_state, target_state)
    vstate_sampler = chpt.driver.method_kwargs.get("vstate_sampler", None)
    if vstate_sampler is not None:
        sampler_bytes = state_dict.get("vstate_sampler")
        if sampler_bytes is not None:
            # The importance sampler has its own parameters, chains and RNG.
            # Restore using its own template, which can differ from the state.
            restored_sampler = flax.serialization.from_bytes(vstate_sampler, sampler_bytes)
            _update_state(vstate_sampler, restored_sampler)
        elif chpt.driver.method_kwargs.get("evolving_sampler", False):
            # Older checkpoints without a separate sampler used the evolving
            # variational state as a fallback; its independent RNG is unavailable.
            _update_state(vstate_sampler, vstate)

    metadata = state_dict.get("sampler_cache")
    if metadata is None:
        if hasattr(chpt.driver.state, "sampler_state"):
            warnings.warn(
                "Checkpoint lacks sampler cache metadata; exact continuation "
                "of cached Markov samples cannot be guaranteed.", UserWarning,
            )
    else:
        for name, state in (("vstate", chpt.driver.state),
                            ("target_state", chpt.driver.target_state),
                            ("vstate_sampler", vstate_sampler)):
            entry = metadata.get(name)
            if (state is None or entry is None or not entry["has_cached_samples"]
                    or (name == "vstate_sampler" and "vstate_sampler" not in state_dict)):
                continue
            # The ordinary NetKet serialization contains the pre-batch state.
            # Keep it for future NetKet serializations while restoring the live
            # post-batch state and the cached samples as they were at the save.
            state._sampler_state_previous = state.sampler_state
            state.sampler_state = flax.serialization.from_bytes(
                state.sampler_state, entry["live_sampler_state"]
            )
            samples = flax.serialization.msgpack_restore(entry["samples"])
            sigma = getattr(state.sampler_state, "σ", None)
            if sigma is not None and hasattr(sigma, "sharding"):
                samples = jax.device_put(samples, sigma.sharding)
            else:
                samples = jnp.asarray(samples)
            state._samples = samples
    # one per op_nr

    binary_dthetadt_est = state_dict.get("dthetadt_est", None)
    if binary_dthetadt_est is not None:
        est = DtThetaGuess(chpt.driver.state)
        dthetadt_est = {
            int(k):flax.serialization.from_bytes(est, v) for k, v in binary_dthetadt_est.items()
        }
        chpt.driver._dthetadt_est = dthetadt_est
    return chpt
    
def _update_state(vstate, vstate_new):
    if vstate is None:
        return
    if jax.tree.structure(vstate.variables) != jax.tree.structure(vstate_new.variables):
        return
    vstate.reset()
    vstate.variables = vstate_new.variables
    
    if hasattr(vstate, "sampler_state"):
        vstate.sampler_state = vstate_new.sampler_state

    return vstate
    
flax.serialization.register_serialization_state(
    DynamicsCheckpoint,
    serialize_dynamics_checkpoint,
    deserialize_dynamics_checkpoint,
)
