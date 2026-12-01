import flax.linen as nn
from netket.utils.types import NNInitFunc
from typing import Any, Callable, Sequence
from functools import partial
import netket.experimental as nkx
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import jax.numpy as jnp
import netket.nn as nknn
from functools import partial
import netket as nk
from netket.hilbert import SpinOrbitalFermions
from netket.hilbert import AbstractHilbert
from netket.graph import Graph
from netket.utils.types import NNInitFunc, DType
from src.models.utils import logdetexp_cmplx, sum_in_logspace
from src.models import OneTwoBodyJastrow
from .jastrow_legacy import CategoricalJastrow
from src.utils import safe_log, reim_to_complex_array

# def close_to_diag_init(graph, stddev=1e-2, U=1):
#     mat = graph.distances()
#     Udist = jnp.exp(-mat)
#     def _close_to_diag_init(key, shape, dtype):
#         assert len(shape) == 3

class TFDState(nn.Module):
    """ 
        Most basic implementation of a TFD state with backflow transformation in the most basic form.
    """
    hilbert: AbstractHilbert
    graph: Graph
    n_layers: int = 1
    hidden_dim: int = 8
    output_dim_orbs: int = 1
    use_bf: bool = True
    use_j: bool = True
    small_det: bool = False
    # the inifinite temperature limit of the following is delta_ij (!!!)
    pair_matrix_init: jax.Array = jax.nn.initializers.normal(1e-2)
    prefac_init: Callable = jax.nn.initializers.ones
    param_dtype: DType = jnp.float64
    
    
    @nn.compact
    def __call__(self, occ_d):
        occ_d = jnp.rint(occ_d).astype(jnp.int8)
        occ_d = occ_d.reshape(-1, occ_d.shape[-1])
        batch_size = occ_d.shape[0]
        n_modes = self.hilbert.size
        n_orbitals = self.hilbert.n_orbitals
        hi_d = nk.hilbert.DoubledHilbert(self.hilbert)
        assert occ_d.shape[-1] == hi_d.size
        n_spin_subsectors = self.hilbert.n_spin_subsectors
        occ_ph, occ_tf = jnp.split(occ_d, 2, axis=-1)
        # now build the backflow and pair orbitals
        # \phi(x_i, ~x_j)
        
        # first get the mean field behavior
        phi_pair_mat = None
        if self.pair_matrix_init is not None:
            # watch out, the part below is not symmetric........
            phi_pair_mat = self.param("pair_matrix", wrap_complex_init(self.pair_matrix_init), (n_modes, n_modes, 2), self.param_dtype)
            phi_pair_mat = reim_to_complex_array(phi_pair_mat)
            phi_pair_mat = safe_log(phi_pair_mat) # if we work in logspace        
        
        if self.use_j or self.use_bf:
            # introduce a variable to easily introduce mean field behavior
            # this multiplies everything that has to be 0 when reaching a mean field thermal state
            if self.prefac_init is None:
                prefac_nmf = 1
            else:
                prefac_nmf = self.param("prefac_nmf", self.prefac_init, (), self.param_dtype)
                prefac_nmf = jnp.clip(prefac_nmf, min=0) # anything < 0 is to 0
                # prefac_nmf = jax.nn.relu(prefac_nmf) # anything < 0 is to 0
            
            # use locality first
            # x_ph = occ_ph
            # x_tf = occ_tf
            # if n_spin_subsectors == 1:
            #     x_ph = x_ph[...,None]
            #     x_tf = x_tf[...,None]
            # else:
            #     x_ph = jnp.split(x_ph, n_spin_subsectors, axis=-1)
            #     x_ph = jnp.stack(x_ph, axis=-1)
            #     x_tf = jnp.split(x_tf, n_spin_subsectors, axis=-1)
            #     x_tf = jnp.stack(x_tf, axis=-1)
            # x_d = jnp.concatenate([x_ph, x_tf], axis=-1)
            # x_d = (x_d-0.5)/jnp.sqrt(2) # center
            # assert x_d.shape == (batch_size, self.hilbert.n_orbitals, n_spin_subsectors*2)
            x_d = (occ_d-0.5)/jnp.sqrt(2) # center
            

        if self.use_bf:
            # now do backflow
            # output must be (n_modes, n_modes) complex numbers to select from
            if self.small_det:
                output_dim = n_orbitals*n_orbitals*n_spin_subsectors # blockwise structure
            else:
                output_dim = n_modes*n_modes
            
            # simplest ever:
            x_d = x_d.reshape(batch_size, -1) # flat, no locality, can be bad
            
            output_dim_orbs = self.output_dim_orbs
            if output_dim_orbs == 1:
                output_activation = None
            else:
                output_activation = nk.nn.log_cosh
                
            phi_pair_mat_bf = DeepFFNN(
                output_dim,
                hidden_dim=self.hidden_dim,
                layernorm=True,
                output_dim_per_orbital=output_dim_orbs,
                n_layers=self.n_layers,
                param_dtype=self.param_dtype,
                use_visible_bias=True,
                output_activation=output_activation,
            )(x_d)
            if self.small_det:
                phi_pair_mat_bf = jnp.split(phi_pair_mat_bf, n_spin_subsectors, axis=-1)
                phi_pair_mat_bf = list(map(lambda x: x.reshape(batch_size, n_orbitals, n_orbitals), phi_pair_mat_bf))
                phi_pair_mat_bf = jax.vmap(jax.scipy.linalg.block_diag)(*phi_pair_mat_bf)
            else:
                phi_pair_mat_bf = phi_pair_mat_bf.reshape(batch_size, n_modes, n_modes)
            assert phi_pair_mat_bf.shape == (batch_size, n_modes, n_modes)
            
            if phi_pair_mat is None:
                # we will make a matrix to initialize a bit more stable in the beginning (!!!)
                # something that looks like the infinite temperature mean field (!!!)
                diag_cte = self.param("diag_cte", jax.nn.initializers.ones, (2,), self.param_dtype)
                diag_cte = reim_to_complex_array(diag_cte)
                phi_pair_mat = jnp.diag(jnp.full((n_modes,), diag_cte)) # make an eye
            phi_pair_mat = sum_in_logspace(phi_pair_mat, phi_pair_mat_bf, b=[1, prefac_nmf])
        else:
            assert phi_pair_mat is not None, "must provide backflow if mean field is zero"
            phi_pair_mat = jnp.broadcast_to(phi_pair_mat, (batch_size, n_modes, n_modes))
        
        # now select from this matrix and take the determinant
        def _make_determinant(Mx, occx_ph, occx_tf):
            assert occx_ph.shape == occx_tf.shape == (n_modes,)
            idxs_ph = jnp.where(occx_ph, size=self.hilbert.n_fermions)[0]
            idxs_tf = jnp.where(occx_tf, size=self.hilbert.n_fermions)[0]
            assert Mx.shape == (n_modes, n_modes)
            Mx_sel = Mx[idxs_ph,:][:,idxs_tf]
            return logdetexp_cmplx(Mx_sel) # taking exponential here!
        
        # return jax.vmap(_make_determinant, in_axes=(None, 0, 0))(phi_pair_mat, occ_ph, occ_tf)
        
        logpsi = jax.vmap(_make_determinant)(phi_pair_mat, occ_ph, occ_tf)
        
        # add two body jastrow for each side
        if self.use_j:
            j_int = OneTwoBodyJastrow(self.hilbert, param_dtype=self.param_dtype, minimal=True, graph=self.graph)
            logpsi += prefac_nmf*j_int(occ_ph)
            logpsi += prefac_nmf*j_int(occ_tf)
            logpsi += prefac_nmf*CategoricalJastrow(self.hilbert, self.graph, param_dtype=self.param_dtype, include_internal=False)(occ_d)
        
        return logpsi
        
        
class DeepFFNN(nn.Module):
    output_dim: int
    hidden_dim: int = 8
    output_dim_per_orbital: int = 8
    n_layers: int = 1
    layernorm: bool = False
    kernel_init: Callable = jax.nn.initializers.he_normal()
    output_kernel_init: Callable = jax.nn.initializers.variance_scaling(0.01, 'fan_in', 'truncated_normal')
    param_dtype: DType = jnp.float64
    activation: Callable = nn.gelu
    use_visible_bias: bool = False
    output_activation: Callable = nk.nn.log_cosh
    
    @nn.compact
    def __call__(self, x):
        for ilayer in range(self.n_layers-1):
            if self.layernorm:
                x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
            x = nn.Dense(self.hidden_dim, kernel_init=self.kernel_init, param_dtype=self.param_dtype)(x)
            if ilayer != self.n_layers-1:
                x = self.activation(x)
        if self.use_visible_bias:
            x_vis = x.copy() # before or after layernorm?
        # somehow, this layernorm appears to give worse results
        # if self.layernorm and self.n_layers > 1: # let's just stick to this
        #     x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
        # we should initialize this away from 0, to avoid the high curvarture (!)
        x = nn.Dense(self.output_dim*self.output_dim_per_orbital*2, kernel_init=self.output_kernel_init, param_dtype=self.param_dtype)(x)
        x = x.reshape(*x.shape[:-1], self.output_dim, self.output_dim_per_orbital, 2) # do something RBM like
        x = reim_to_complex_array(x)
        if self.output_activation:
            x = self.output_activation(x)
            
        x = x.sum(axis=-1) # sum the hidden dim
        x /= jnp.sqrt(self.hidden_dim)
        
        if self.use_visible_bias:
            # this can operate as a mean field factor
            # doesn't go to many outputs, just a single one per output dimension
            v_bias = nn.Dense(self.output_dim*2, use_bias=False, kernel_init=self.output_kernel_init, param_dtype=self.param_dtype, name="visible_bias")(x_vis)
            v_bias /= jnp.sqrt(self.hidden_dim)
            v_bias = v_bias.reshape(*v_bias.shape[:-1], self.output_dim, 2) # do something RBM like
            v_bias = reim_to_complex_array(v_bias)
            x += v_bias
        
        assert x.shape[-1] == self.output_dim
        return x

def wrap_complex_init(init_fn):
    def _init_fn(key, shape, dtype):
        assert shape[-1] == 2, f"must be just extra axis for complex values"
        mat = init_fn(key, shape[:-1], dtype)
        mat = jnp.stack([
            mat,
            jax.nn.initializers.zeros(key, shape[:-1], dtype=dtype)
        ], axis=-1)
        assert mat.shape == shape
        return mat
    return _init_fn

