import flax.linen as nn
from netket.utils.types import NNInitFunc
from netket.nn.masked_linear import default_kernel_init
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
try:
    from netket.hilbert import SpinOrbitalFermions
except ImportError:
    from netket.experimental.hilbert import SpinOrbitalFermions
from netket.utils.types import NNInitFunc, DType
from netket.nn.masked_linear import default_kernel_init
from netket import jax as nkjax
from netket.hilbert import AbstractHilbert
from netket.graph import Graph
from src.models.utils import lecun_normal_scale

from ..utils import logdetexp_cmplx
# from src.utils import logdet, print_mpi, complex_dtype, logdetexp_cmplx as logdetexp
from functools import partial
from src.utils import reim_to_complex_array
from .shared import get_distances_integers

class OneTwoBodyJastrow(nn.Module):
    hilbert: Any
    param_dtype: DType = jnp.float64
    kernel_init: Any = jax.nn.initializers.normal()
    graph: Any = None

    @nn.compact
    def __call__(self, x):
        nocc = x.reshape(-1, x.shape[-1])
        n_orbs = self.hilbert.n_orbitals
        n_modes = nocc.shape[-1]
        has_spin = self.hilbert.spin is not None
        if not has_spin:    
            assert n_modes == n_orbs
        # forget about spin for now
            
        positions = np.rint(self.graph.positions).astype(int)

        # two body (only unique edge interactions)
        # we will split U (same spin) and V terms (opposite spin)

        ###### V term ##########
        # SAME spin interaction (up up != down down)
        # get the distances for given spin
        assert self.graph is not None, "must provide graph for minimal"
        Nvecs, distv, _, _ = get_distances_integers(
            positions, self.graph.extent,
            absv=True,
        ) # does not include spin, but includes self interactions
        W2_same = self.param("W_2b_same", self.kernel_init, (Nvecs,2), self.param_dtype)
        W2_same = reim_to_complex_array(W2_same)
        W2_same = W2_same[distv]
        # remove the diagonal (?)
        if has_spin:
            nocc_up, nocc_dn = jnp.split(nocc, 2, axis=-1)
            two_body = jnp.einsum("bi,ij,bj->b", nocc_up, W2_same, nocc_up) / distv.size
            two_body += jnp.einsum("bi,ij,bj->b", nocc_dn, W2_same, nocc_dn)/ distv.size
        else:
            two_body = jnp.einsum("bi,ij,bj->b", nocc, W2_same, nocc)/ distv.size
            
        ###### U term ##########
        if has_spin: # otherwise this term does not exist
            assert self.graph is not None, "must provide graph for minimal"
            Nvecs, distv, _, _ = get_distances_integers(
                positions, self.graph.extent,
                absv=True,
            ) 
            W2_opp = self.param("W_2b_opp", self.kernel_init, (Nvecs, 2), self.param_dtype)
            W2_opp = reim_to_complex_array(W2_opp)
            W2_opp = W2_opp[distv] # does not include the 
            two_body = jnp.einsum("bi,ij,bj->b", nocc_up, W2_opp, nocc_dn)/ distv.size
        else:
            # cannot occur without spin
            pass

        return -two_body


       
class CategoricalJastrow(nn.Module):
    """ 
    ALWAYS different per spin type.
    This is only dependent on the distance otherwise.
    """
    hilbert: AbstractHilbert
    graph: Graph
    param_dtype: DType = jnp.float64
    symm_pa: bool = False
    
    @nn.compact
    def __call__(self, occ_d):
        occ_d = occ_d.reshape(-1, occ_d.shape[-1])
        hi_d = nk.hilbert.DoubledHilbert(self.hilbert)
        assert occ_d.shape[-1] == hi_d.size
        n_spin_subsectors = self.hilbert.n_spin_subsectors
        occ_ph, occ_tf = jnp.split(occ_d, 2, axis=-1)
        
        positions = np.rint(self.graph.positions).astype(int)
        Nvecs, distv, _, _ = get_distances_integers(positions, self.graph.extent, absv=True)
        
        # we will encode the spin choices categorically, e.g. [unocc=0, up=1, down=2, doubly=3]
        n_categories = 2**n_spin_subsectors
        W_doubled = self.param("WJastrowDoubled", lecun_normal_scale(stddev=1e-3), (n_categories, n_categories, Nvecs, 2), self.param_dtype)
        W_doubled = reim_to_complex_array(W_doubled)
        cat_ph = _categorize(occ_ph, n_spin_subsectors)
        cat_tf = _categorize(occ_tf, n_spin_subsectors)
        J = jax.vmap(
            lambda cph, ctf:
            jnp.mean(W_doubled[cph[:,None], ctf[None,:], distv])
        )(cat_ph, cat_tf)
        assert J.shape == (occ_d.shape[0],)
        # Wij_doubled = W_doubled[cat_ph[:,:,None], cat_tf[:,None,:], distv]
        # J = jax.vmap(jnp.mean)(Wij_doubled)         
                                        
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