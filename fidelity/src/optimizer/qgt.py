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

from typing import Optional, Union
from functools import partial

import jax
from jax import numpy as jnp
from flax import struct

from netket.utils.types import PyTree, Array
from netket.utils import mpi#, timing
import netket.jax as nkjax
from netket.nn import split_array_mpi

from netket.optimizer.linear_operator import LinearOperator, Uninitialized

from netket.optimizer.qgt.common import check_valid_vector_type
from netket.optimizer.qgt.qgt_jacobian_pytree import QGTJacobianPyTreeT
from netket.optimizer.qgt.qgt_jacobian import QGTJacobian_DefaultConstructor, QGTJacobianPyTree
# from netket.optimizer.qgt.qgt_jacobian_pytree_logic import mat_vec
from netket.utils import timing

from src.utils import mpi_logsumexp_jax

@timing.timed
def QGTJacobianPyTreeImp(
    vstate=None,
    *,
    mode: Optional[str] = None,
    holomorphic: Optional[bool] = None,
    diag_shift=None,
    diag_scale=None,
    chunk_size=None,
    vstate_sampler=None,
    **kwargs,
) -> "QGTJacobianPyTreeT":
    """
    Semi-lazy representation of an S Matrix where the Jacobian O_k is precomputed
    and stored as a PyTree.

    The matrix of gradients O is computed on initialisation, but not S,
    which can be computed by calling :code:`to_dense`.
    The details on how the ⟨S⟩⁻¹⟨F⟩ system is solved are contained in
    the field `sr`.

    Numerical estimates of the QGT are usually ill-conditioned and require
    regularisation. The standard approach is to add a positive constant to the diagonal;
    alternatively, Becca and Sorella (2017) propose scaling this offset with the
    diagonal entry itself. NetKet allows using both in tandem:

    .. math::

        S_{ii} \\mapsto S_{ii} + \\epsilon_1 S_{ii} + \\epsilon_2;

    :math:`\\epsilon_{1,2}` are specified using `diag_scale` and `diag_shift`,
    respectively.

    Args:
        vstate: The variational state
        mode: "real", "complex" or "holomorphic": specifies the implementation
              used to compute the jacobian. "real" discards the imaginary part
              of the output of the model. "complex" splits the real and imaginary
              part of the parameters and output. It works also for non holomorphic
              models. holomorphic works for any function assuming it's holomorphic
              or real valued.
        holomorphic: a flag to indicate that the function is holomorphic.
        diag_scale: Fractional shift :math:`\\epsilon_1` added to diagonal entries (see above).
        diag_shift: Constant shift :math:`\\epsilon_2` added to diagonal entries (see above).
        chunk_size: If supplied, overrides the chunk size of the variational state
                    (useful for models where the backward pass requires more
                    memory than the forward pass).
    """
    
    if vstate_sampler is None:
        # just pass to default case, so best to always use IMP!
        return QGTJacobianPyTree(
            vstate=vstate,
            mode=mode,
            holomorphic=holomorphic,
            diag_shift=diag_shift,
            diag_scale=diag_scale,
            chunk_size=chunk_size,
            **kwargs
        )

    if vstate is None:
        return partial(
            QGTJacobianPyTreeImp,
            mode=mode,
            holomorphic=holomorphic,
            chunk_size=chunk_size,
            diag_shift=diag_shift,
            diag_scale=diag_scale,
            vstate_sampler=vstate_sampler,
            **kwargs,
        )


    from netket.vqs import FullSumState

    if isinstance(vstate, FullSumState):
        samples = split_array_mpi(vstate._all_states)
        pdf = split_array_mpi(vstate.probability_distribution())
    elif vstate_sampler is None:
        samples = vstate.samples
        pdf = None
    else:
        # IMPORTANT: don't set the parameters here, since this will regenerate the samples as well!!!
        # so: you should set the variables in the beginning of the energy computations
        samples = vstate_sampler.samples # importance samples
        if samples.ndim >= 3:
            # use jit so that we can do it on global shared array
            samples = jax.jit(jax.lax.collapse, static_argnums=(1, 2))(samples, 0, 2)
        log_pdf_sampler = vstate_sampler.sampler.log_pdf(vstate_sampler._apply_fun)(vstate_sampler.variables, samples)
        log_pdf_state = 2*vstate.log_value(samples).real
        # compute the importance sampling weights
        log_w = log_pdf_state - log_pdf_sampler
        # NOTE: must SUM to 1 (netket convention)!
        log_w -= mpi_logsumexp_jax(log_w) 
        # log_w -= mpi_logmeanexp_jax(log_w)
        # # currently, E[pdf] = 1, so: sum(pdf / Ns) = 1
        # # NOTE: must SUM to 1 (netket convention)!
        # log_w -= jnp.log(vstate_sampler.n_samples)
        pdf = jnp.exp(log_w) # call it pdf for consistency with the other code

    if chunk_size is None and hasattr(vstate, "chunk_size"):
        chunk_size = vstate.chunk_size

    return QGTJacobian_DefaultConstructor(
        vstate._apply_fun,
        vstate.parameters,
        vstate.model_state,
        samples,
        dense=False,
        pdf=pdf,
        mode=mode,
        holomorphic=holomorphic,
        diag_shift=diag_shift,
        diag_scale=diag_scale,
        chunk_size=chunk_size,
        **kwargs,
    )