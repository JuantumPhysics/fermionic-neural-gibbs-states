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

from .utils import logdetexp_cmplx
# from src.utils import logdet, print_mpi, complex_dtype, logdetexp_cmplx as logdetexp
from functools import partial
from src.utils import reim_to_complex_array

def k_orbitals(L, D, Nf):
    if L == 1:
        return np.zeros((L, D))
    n = np.arange(2*L-1)
    n -= L-1
    n = n[1:] # periodicity
    k = 2*np.pi/L*n
    k = np.meshgrid(*(k,)*D)
    k = list(map(lambda x: x.flatten(), k))
    k = np.stack(k, axis=-1)
    k = sort_k(k)
    k = k[:Nf]
    return k

def sort_k(k):
    idx = np.argsort(np.linalg.norm(k, axis=1))
    k_sorted = k[idx,:]
    return k_sorted

# defines the lattice coordinates of the sites in real and k-space
def _lattice_coord(extent, Nf):
    D = len(extent)
    L = extent[0]
    assert all((l==L) for l in extent)
    # coordinates of the lattice sites in real space
    r = np.arange(L)
    r = np.meshgrid(*(r,)*D)
    r = list(map(lambda x: x.flatten(), r))
    r = np.stack(r, axis=-1)
    k = k_orbitals(L, D, Nf)
    return r, k

def _where_idx(x, Nf):  # get idx of where particles lie given configuration |x>
    return jnp.where(x, size=Nf)


def free_initializers(hi, graph, stddev=0):
    assert len(hi.n_fermions_per_spin) == 2, f"got {hi.n_fermions_per_spin}"
    extent = graph.extent
    Ns = graph.n_nodes
    r, k = _lattice_coord(extent, max(hi.n_fermions_per_spin))

    def _free_initializers(key, shape, dtype):
        n_det, Nf, n_orbs = shape
        assert n_det == 1, f"can only do 1 determinant for the free case, but following shape was requested: {shape}"
        assert n_orbs == Ns, f"asked for shape {shape}, while we has Ns={Ns} and {hi.n_fermions_per_spin} before"
        k_Nf = k[:Nf, :]
        #print_mpi("K VECTORS:", k_Nf)
        orbs = jnp.exp(1j * k_Nf @ r.T)
        orbs = orbs[None, ...] # ndet = 1 dimension
        orbs += jax.random.normal(key, shape=orbs.shape)*stddev
        assert orbs.shape == shape, f"got shape {orbs.shape} vs {shape}"
        return orbs.astype(dtype)
    
    return _free_initializers

# def free_particle_orbitals_init(hilbert):
#     def free_particle_orbitals_init(key, shape, dtype=jnp.complex128):
        
def normalized_orbital_init(kernel=None):
    if kernel is None:
        kernel = jax.nn.initializers.normal(stddev=0.01)
    def _normalized_orbital_init(key, shape, dtype):
        mat = kernel(key, shape, dtype)
        mat_norm = jnp.linalg.norm(mat, axis=-1, keepdims=True)
        mat /= mat_norm
        return mat.astype(dtype)
    return _normalized_orbital_init
    
class SlaterOld(nn.Module):
    # currently unrestricted
    # single determinant
    hilbert: Any
    param_dtype: DType = jnp.complex128
    mf_init: Any = jax.nn.initializers.normal(stddev=0.01)
    twob_jastrow: Callable = None
    extra_jastrow: Callable = None
    backflow: Callable = None
    restricted: bool = True
    n_det: int  = 1
    normalize: bool = False
    

    @nn.compact
    def __call__(self, x):
        batch_shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])

        n_per_spin = self.hilbert.n_fermions_per_spin
        n_spin_states = len(n_per_spin)
        n_max = max(n_per_spin)
        restricted = self.restricted
        if self.backflow:
            restricted = False # always
        
        mf_init = normalized_orbital_init(kernel=self.mf_init)
        
        occ = jnp.isclose(x, 1)

        log_det = 0.
        
        x_scaled = x - 0.5
        x_scaled /= jnp.sqrt(2)
        
        
        if self.n_det > 0: # if 0, just do jastrow
            if self.backflow:
                phi_bf = self.backflow(x_scaled)
                assert len(phi_bf) == n_spin_states
            else:
                phi_bf = [0]*n_spin_states
                
            if self.n_det > 1 and self.normalize:
                weights = self.param("det_weights", jax.nn.initializers.ones, (self.n_det,), self.param_dtype)
            else:
                weights = None
            
            _No = self.hilbert.n_orbitals
            if restricted: # single one
                assert self.backflow is None, "cannot do backflow with restricted"
                phi_mf = self.param("mf_phi", mf_init, (self.n_det, n_max, _No), self.param_dtype)
                phi = phi_mf
            _occ_split = jnp.split(occ, n_spin_states, axis=-1) # split evenly in 2
            for i_spin, (_occ, _Ne) in enumerate(zip(_occ_split, n_per_spin)):
                if _Ne > 0:
                    if not restricted: # new every time
                        phi_mf = self.param(f"mf_phi_{i_spin}", mf_init, (self.n_det, n_max, _No), self.param_dtype)
                        phi = phi_mf + phi_bf[i_spin] # watch out, if bf, it has a batch axis
                    log_det = log_det + _make_slater(phi, _occ, Ne=_Ne, normalize=self.normalize, weights=weights)
            # if self.normalize: # we will keep an overall normalization factor
            log_det += self.param("phi_scaling", jax.nn.initializers.ones, (), self.param_dtype)

        if self.twob_jastrow is not None:
            log_det = log_det + self.twob_jastrow(x)
        if self.extra_jastrow is not None:
            log_det = log_det + self.extra_jastrow(x_scaled)

        return log_det.reshape(batch_shape)

def _make_slater(phi, occ, *, Ne, normalize, orbs_in_logspace, weights=None):
    # select
    if phi.ndim == 4: # backflow: has extra batch axis
        return jax.vmap(partial(_make_slater, Ne=Ne, normalize=normalize, orbs_in_logspace=orbs_in_logspace), in_axes=0, out_axes=0)(phi, occ)
    elif phi.ndim == 3 and occ.ndim == 2: # still to vmap over batch in occ
        return jax.vmap(partial(_make_slater, Ne=Ne, normalize=normalize, orbs_in_logspace=orbs_in_logspace), in_axes=(None, 0), out_axes=0)(phi, occ)
    
    # part below is for a single flat sample
    assert phi.ndim == 3, f"got {phi.shape}" # first axis is n_det
    assert occ.ndim == 1, f"got {occ.shape}"
    assert occ.shape[-1] == phi.shape[-1], f"both must be orbitals, but got {occ.shape}, vs {phi.shape}"
    n_det = phi.shape[0]
    if normalize: # normalize each of the orbitals over the lattice (to keep a good normalization)
        if orbs_in_logspace:
            raise NotImplementedError("Look into this...")
        # phi = (n_det, ne, n_sites)
        phi_norm = jnp.linalg.norm(phi, axis=-1, keepdims=True)
        phi /= phi_norm # it's an arbitrary factor and total normalization shouldn't matter
        # phi /= jax.lax.stop_gradient(phi_norm) # it's an arbitrary factor and total normalization shouldn't matter
    locs = jnp.where(occ, size=Ne)[0]
    phi_mat = phi[:, :Ne, locs]
    # phi_mat = (n_det, Nf, Nf)
    assert phi_mat.shape[-2] == phi_mat.shape[-1] == Ne, "phi_mat = {phi_mat.shape}"

    if orbs_in_logspace:
        log_det = logdetexp_cmplx(phi_mat)
    else:
        log_det = nk.jax.logdet_cmplx(phi_mat) # vectorized automatically
    
    
    if n_det == 1:
        log_det = log_det.squeeze(0)
    else:
        if weights is not None:
            assert weights.size == n_det
            weights = weights[:,None,None]
        log_det = nk.jax.logsumexp_cplx(log_det + 0j, b=weights, axis=0) # sum the determinants
    # signs, log_det = jax.vmap(vmap_logdet_matmul)(phi_mat) # also vmap over n_det
    # log_det = log_det + jnp.log(signs.astype(complex))
    # log_det = nk.jax.logsumexp_cplx(log_det, axis=0) # sum the determinants
    return log_det

class OneTwoBodyJastrow(nn.Module):
    hilbert: Any
    param_dtype: DType = jnp.float64
    kernel_init: Any = jax.nn.initializers.normal()
    include_one_body: bool = False
    minimal: bool = False # translation invariant construction if True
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

        # one body
        if not self.include_one_body:
            one_body = 0
        else:
            if self.minimal: # means translation invariant
                n_params = 2 if has_spin else 1
                W1 = self.param("W_1b", self.kernel_init, (n_params,2), self.param_dtype)   
                W1 = reim_to_complex_array(W1)
                W1 = jnp.repeat(W1, n_orbs)
            else:
                W1 = self.param("W_1b", self.kernel_init, (n_modes,2), self.param_dtype)
                W1 = reim_to_complex_array(W1)
            one_body = nocc.dot(W1)
            
        n_spin_states = 2 if has_spin else 1
        positions = self.graph.positions

        # two body (only unique edge interactions)
        # we will split U (same spin) and V terms (opposite spin)

        ###### V term ##########
        n_same_pairs = (n_orbs-1)*n_orbs//2 # does not contain the diagonal
        if self.minimal:
            # SAME spin interaction (up up != down down)
            # get the distances for given spin
            assert self.graph is not None, "must provide graph for minimal"
            # rij_idxs, n_rij = distances_from_positions(
            #     positions,
            #     pbc=np.all(self.graph._pbc),
            #     extent=self.graph.extent,
            #     include_diag=False
            # ) # does not include spin, but includes self interactions
            rij_idxs, n_rij = distances_from_positions(
                self.graph,
                include_diag=False
            ) # does not include spin, but includes self interactions
            assert rij_idxs.size == n_same_pairs, f"rij = {rij_idxs.shape} vs n_pairs = {n_same_pairs}"
            # following has redundant parameters for same spin distance = 0
            W_shape = (n_rij,2) if has_spin else (n_rij,)
            W2_same = self.param("W_2b_same", self.kernel_init, (*W_shape,2), self.param_dtype) # one for each spin case
            W2_same = reim_to_complex_array(W2_same)
            W2_same = W2_same[rij_idxs] # does not include the 
        else:
            W_shape = (n_same_pairs,2) if has_spin else (n_same_pairs,)
            W2_same = self.param("W_2b_same", self.kernel_init, (*W_shape,2), self.param_dtype) # one for each spin case
            W2_same = reim_to_complex_array(W2_same)

        # now make the Jastrow term
        assert W2_same.size == n_spin_states*n_same_pairs, f"{W2_same.shape} != {n_spin_states*n_same_pairs}"
        if has_spin:
            triu_indices = np.triu_indices(n_orbs, k=1)
            nocc_up, nocc_dn = jnp.split(nocc, 2, axis=-1)
            nij_dn = nocc_dn[:, triu_indices[0]]*nocc_dn[:, triu_indices[1]]
            nij_up = nocc_up[:, triu_indices[0]]*nocc_up[:, triu_indices[1]]
            two_body = nij_dn.dot(W2_same[:,0]) + nij_up.dot(W2_same[:,1])
        else:
            triu_indices = np.triu_indices(n_modes, k=1)
            nij = nocc[:, triu_indices[0]]*nocc[:, triu_indices[1]]
            two_body = nij.dot(W2_same)

        ###### U term ##########
        if has_spin: # otherwise this term does not exist
            # opposite spin interaction (up down == down up, and up/down pair per site !)
            n_opp_pairs = n_orbs*(n_orbs-1)//2 + n_orbs # only the upper triangle, since otherwise we double count up down == down up
            if self.minimal:
                assert self.graph is not None, "must provide graph for minimal"
                # rij_idxs, n_rij = distances_from_positions(
                #     positions,
                #     pbc=np.all(self.graph._pbc),
                #     extent=self.graph.extent,
                #     include_diag=True
                # ) # does not include spin, but includes self interactions
                rij_idxs, n_rij = distances_from_positions(
                    self.graph,
                    include_diag=True
                ) # does not include spin, but includes self interactions
                assert rij_idxs.size == n_opp_pairs, f"rij = {rij_idxs.shape} vs n_opp_pairs = {n_opp_pairs}"
                # following has redundant parameters for same spin distance = 0
                W2_opp = self.param("W_2b_opp", self.kernel_init, (n_rij,2), self.param_dtype)
                W2_opp = reim_to_complex_array(W2_opp)
                W2_opp = W2_opp[rij_idxs] # does not include the 
            else:
                W2_opp = self.param("W_2b_opp", self.kernel_init, (n_opp_pairs,2), self.param_dtype)
                W2_opp = reim_to_complex_array(W2_opp)
                
            # now make the jastrow term
            assert W2_opp.size == n_opp_pairs
            triu_indices = np.triu_indices(n_orbs, k=0) # includes the diagonal!
            nocc_dn, n_occ_up = jnp.split(nocc, 2, axis=-1)
            nij = nocc_dn[:, triu_indices[0]]*nocc_up[:, triu_indices[1]]
            two_body += nij.dot(W2_opp)
        else:
            # cannot occur without spin
            pass

        return -(one_body + two_body)

def edge_index(hilbert, u, v, include_diag=False):
    # inverse of the indexing above !
    n_nodes = hilbert.n_orbitals
    mat = np.zeros((n_nodes, n_nodes), dtype=int)
    triu_indices = np.triu_indices(n_nodes, k=(0 if include_diag else 1))
    mat[triu_indices[0], triu_indices[1]] = np.arange(triu_indices[0].size)
    mat = mat + np.triu(mat, k=1).T # copy upper triangle without the diagonal
    u = u % hilbert.n_orbitals
    v = v % hilbert.n_orbitals
    return mat[u, v]

# def distances_from_positions(positions, pbc=True, extent=None, include_diag=False, return_ij_map=False):
#     ri = positions.astype(int)
#     n_sites = ri.shape[0]
#     rij = np.abs(ri[None,:,:] - ri[:,None,:])
#     if pbc:
#         assert extent is not None
#         extent = np.array(extent)
#         dmax = extent // 2 
#         rij = dmax - np.abs(dmax - rij)        
#     rij = np.linalg.norm(rij, axis=-1)
#     triu_indices = np.triu_indices(n_sites, k=(0 if include_diag else 1))
#     rij_triu = rij[triu_indices[0], triu_indices[1]]
#     rij_uniq, rij_idxs = np.unique(rij_triu, return_inverse=True)
#     n_rij = rij_uniq.size
#     # introduce a map:
#     # (i, j) -> ij of size (n^2, 1)
#     ij_map = np.zeros((n_sites, n_sites), dtype=int)
#     ij_map[triu_indices[0], triu_indices[1]] = np.arange(triu_indices[0].size)
#     if return_ij_map:
#         return rij_idxs, n_rij, ij_map
#     else:
#         return rij_idxs, n_rij

def distances_from_positions(graph, include_diag=False, return_ij_map=False):
    """ Slightly modified version exploiting functions of g instead."""
    rij = graph.distances()
    n_sites = graph.n_nodes
    triu_indices = np.triu_indices(n_sites, k=(0 if include_diag else 1))
    rij_triu = rij[triu_indices[0], triu_indices[1]]
    rij_uniq, rij_idxs = np.unique(rij_triu, return_inverse=True)
    n_rij = rij_uniq.size
    ij_map = np.zeros((n_sites, n_sites), dtype=int)
    ij_map[triu_indices[0], triu_indices[1]] = np.arange(triu_indices[0].size)
    if return_ij_map:
        return rij_idxs, n_rij, ij_map
    else:
        return rij_idxs, n_rij
        
def triu_ij_map(n, include_diag=False):
    triu_indices = np.triu_indices(n, k=(0 if include_diag else 1))
    ij_map = np.zeros((n,n), dtype=int)
    ij_map[triu_indices[0], triu_indices[1]] = np.arange(triu_indices[0].size)
    return ij_map

