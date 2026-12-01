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
from src.models.utils import lecun_normal_scale
from src.utils import reim_to_complex_array
       
class CategoricalJastrow(nn.Module):
    """ 
    ALWAYS different per spin type.
    This is only dependent on the distance otherwise.
    """
    hilbert: AbstractHilbert
    graph: Graph
    param_dtype: DType = jnp.float64
    symm_pa: bool = False
    include_internal: bool = False # this is better done explicitly for the time evolution elsewhere
    
    @nn.compact
    def __call__(self, occ_d):
        occ_d = occ_d.reshape(-1, occ_d.shape[-1])
        hi_d = nk.hilbert.DoubledHilbert(self.hilbert)
        assert occ_d.shape[-1] == hi_d.size
        n_spin_subsectors = self.hilbert.n_spin_subsectors
        occ_ph, occ_tf = jnp.split(occ_d, 2, axis=-1)
        
        distances = np.rint(self.graph.distances()).astype(int)
        u_dist = np.unique(distances)
        assert all((d in u_dist) for d in distances.ravel())
        # we will encode the spin choices categorically, e.g. [unocc=0, up=1, down=2, doubly=3]
        n_categories = 2**n_spin_subsectors
        W_doubled = self.param("WJastrowDoubled", lecun_normal_scale(stddev=1e-3), (n_categories, n_categories, u_dist.size, 2), self.param_dtype)
        W_doubled = reim_to_complex_array(W_doubled)
        if self.symm_pa:
            # make sure we also symmetrize the spin part correctly, the rest already dependends on the distnace only
            W_doubled = (W_doubled + jnp.swapaxes(W_doubled, 0, 1))/2

        cat_ph = _categorize(occ_ph, n_spin_subsectors)
        cat_tf = _categorize(occ_tf, n_spin_subsectors)
        Wij_doubled = W_doubled[cat_ph[:,:,None], cat_tf[:,None,:], distances]
        J = jax.vmap(jnp.mean)(Wij_doubled)         
        
        if self.include_internal:
            # same process, just between different objects
            W_internal = self.param("WJastrowInternal", lecun_normal_scale(stddev=1e-3), (n_categories, n_categories, u_dist.size-1, 2), self.param_dtype)
            W_internal = reim_to_complex_array(W_internal)
            Wij_internal = W_internal[cat_ph[:,:,None], cat_ph[:,None,:], distances-1] # remove self interaction here
            J += jax.vmap(jnp.mean)(Wij_internal)         
                                    
        return J
   
@partial(jax.jit, static_argnums=1)
def _categorize(occ, n_spin_subsectors):
    if not jnp.issubdtype(occ, int):
        occ = jnp.isclose(occ, 1)
    occ_split = jnp.split(occ, n_spin_subsectors, axis=-1)
    occ = jnp.stack(occ_split, axis=-1)
    basis = 2**np.arange(n_spin_subsectors)
    out = occ @ basis
    return out.astype(int) # just to be sure