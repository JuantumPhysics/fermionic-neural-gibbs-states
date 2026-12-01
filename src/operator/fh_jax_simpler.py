import jax
import jax.numpy as jnp
from functools import partial
import numpy as np
from collections import defaultdict

from flax import struct
import warnings
from jax.tree_util import register_pytree_node_class

from netket.utils.types import PyTree
from netket.operator import DiscreteJaxOperator, DiscreteOperator
try:
    from netket.hilbert import SpinOrbitalFermions
except ImportError:
    from netket.experimental.hilbert import SpinOrbitalFermions
from netket.utils.numbers import is_scalar, dtype as get_dtype
import netket as nk
import netket.experimental as nkx


@register_pytree_node_class
class FermiHubbardJax(DiscreteJaxOperator):
    """ Fock basis representation of the Fermi-Hubbard model. 
    The t, U, V etc will always assumed to be REAL! (never checked)
    """
    def __init__(self, hilbert, graph, t=1, U=None, V=None, Vext=None, dtype=jnp.float64):
        if not isinstance(hilbert, SpinOrbitalFermions):
            raise ValueError("FermiHubbardJax requires a SpinOrbitalFermions hilbert space")
        self._t = t
        self._U = U # opposite spin interaction, on site
        self._V = V # equal spin interactions, nearest neighbor
        self._Vext = Vext

        self._graph = graph
        self._max_conn_size = None
        self._n_fermions_per_spin = None
        self._n_fermions = None
        self._n_spin_states = None
        self._edges_list = None
        self._edges = None
        self._initialized = False
        self._dtype = dtype # keep fixed, only then hermitian
        self._is_hermitian = None
        super().__init__(hilbert)
        
    def _reset_caches(self):
        """
        Cleans the internal caches built on the operator.
        """
        self._initialized = False
        self._is_hermitian = None
        self._max_conn_size = None
        
    def __imul__(self, scalar):
        if not is_scalar(scalar):
            # we will overload this as matrix multiplication
            raise NotImplementedError()
        self._t = self._t*scalar
        if self._V is not None:
            self._V = self._V*scalar
        if self._U is not None:
            self._U = self._U*scalar
        if self._Vext is not None:
            self._Vext = self._Vext*scalar

        self._reset_caches()
        return self

    def __mul__(self, scalar):
        if not is_scalar(scalar):
            # we will overload this as matrix multiplication
            return self._op__matmul__(scalar)
        dtype = np.promote_types(self.dtype, get_dtype(scalar))
        op = self.copy(dtype=dtype)
        return op.__imul__(scalar)
    
    def __rmul__(self, scalar):
        return self * scalar
    
    def copy(self, dtype=None):
        if dtype is None:
            dtype = self.dtype
        if not np.can_cast(self.dtype, dtype, casting="same_kind"):
            raise ValueError(f"Cannot cast {self.dtype} to {dtype}")
        return self.__class__(self.hilbert, self._graph, t=self._t, U=self._U, V=self._V, dtype=dtype)
        
    def __repr__(self):
        self._setup()
        return f"FermiHubbardJax(hilbert={self.hilbert}, t={self._t}, U={self._U}, V={self._V})"
        
    def tree_flatten(self):
        self._setup()
        array_data = (
            self._t,
            self._U,
            self._V,
            self._Vext,
            self._edges_list,
            self._edges,
        )
        struct_data = {
            'hilbert': self.hilbert,
            'max_conn_size' : self._max_conn_size,
            'n_fermions' : self._n_fermions,
            'n_fermions_per_spin' : self._n_fermions_per_spin,
            'n_spin_states' : self._n_spin_states,
            'is_hermitian' : self.is_hermitian,
            'dtype' : self.dtype,
        }
        return array_data, struct_data

    @classmethod
    def tree_unflatten(cls, struct_data, array_data):
        t, U, V, Vext, edges_list, edges = array_data
        hilbert = struct_data['hilbert']
        dtype = struct_data['dtype']
        graph = None
        obj = cls(hilbert, graph, t=t, U=U, V=V, Vext=Vext, dtype=dtype)
        obj._max_conn_size = struct_data["max_conn_size"]
        obj._n_fermions_per_spin = struct_data["n_fermions_per_spin"]
        obj._n_fermions = struct_data["n_fermions"]
        obj._n_spin_states = struct_data["n_spin_states"]
        obj._edges_list = edges_list
        obj._edges = edges
        obj._initialized = True
        obj._is_hermitian = struct_data["is_hermitian"]
        return obj
    
    def to_numba(self):
        terms = []
        for s in range(self.hilbert.n_spin_subsectors):
            for u, v in self._graph.edges():                
                u += self.hilbert.n_orbitals*s
                v += self.hilbert.n_orbitals*s
                terms.append(nkx.operator.FermionOperator2nd(self.hilbert, [f"{u}^ {v}", f"{v}^ {u}"], weights=[-self._t, -self._t]))
                if self._V is not None and not np.isclose(self._V, 0):
                    terms.append(nkx.operator.FermionOperator2nd(self.hilbert, [f"{u}^ {u} {v}^ {v}"], weights=[self._V]))
        if self._U is not None and not np.isclose(self._U, 0) and self.hilbert.n_spin_subsectors == 2:
            for u in self._graph.nodes():
                v = u + self.hilbert.n_orbitals
                terms.append(nkx.operator.FermionOperator2nd(self.hilbert, [f"{u}^ {u} {v}^ {v}"], weights=[self._U]))
        if self._Vext is not None and not np.isclose(self._Vext, 0).all():
            for u in range(self.hilbert.size):
                terms.append(nkx.operator.FermionOperator2nd(self.hilbert, [f"{u}^ {u}"], weights=[self._Vext[u]]))  
        return sum(terms)
                

    def _setup(self, force=False):
        if force or not self._initialized:
            n_nodes = self.hilbert.n_orbitals
            n_modes = self.hilbert.size
            if n_nodes != self._graph.n_nodes:
                raise ValueError("Graph and hilbert.n_orbitals mismatch")
            self._n_fermions_per_spin = self.hilbert.n_fermions_per_spin
            if self._n_fermions_per_spin is None:
                raise Exception("FermiHubbardJax is currently only implemented for hilbert spaces with fixed number of fermions")
            self._n_fermions = self.hilbert.n_fermions
            self._n_spin_states = len(self._n_fermions_per_spin)
            self._has_spin = self.hilbert.spin is not None
            _dtype = self._dtype
            _is_hermitian = True

            self._t = jnp.asarray(self._t).real
            _dtype = jnp.promote_types(_dtype, self._t.dtype)
            # we will pray it's hermitian (without jit this will crash)
            # if _is_hermitian:
            #     _is_hermitian = not jnp.iscomplex(self._t)
            
            

            # at half filling or lower, this is the maximum amount of moves per spin
            self._edges = np.array(list(self._graph.edges()))
            _, Ks = np.unique(self._edges, return_counts=True) # get the degree
            if not np.all(Ks[0] == Ks):
                raise NotImplementedError("FermiHubbardJax is currently only implemented for graphs with a constant degree")
            Kmax = np.max(Ks) # maximum degree of the lattice
            edge_dict = defaultdict(list)
            for u, v in self._graph.edges():
                edge_dict[u].append(v)
                edge_dict[v].append(u)
            edge_dict = dict(edge_dict)
            edge_list = [edge_dict[u] for u in self._graph.nodes() if u in edge_dict.keys()]
            self._edges_list = np.array(edge_list)
            # for faster jw strings, we rely on it
            self._edges_list = np.sort(self._edges_list, axis=-1)
            if not np.all(self._edges_list < self.hilbert.n_orbitals):
                raise NotImplementedError("graph must be purely on a single spin part of the hilbert space")      
            self._edges_list = jnp.asarray(self._edges_list) # to run this without jit as well          
            
            # diagonal part
            if not self._has_spin:
                if self._U is not None and not np.isclose(self._U, 0):
                    warnings.warn("Cannot have nonzero U if the hilbert space is spinless, setting U=0")
                self._U = None
            elif self._U is not None:
                self._U = jnp.asarray(self._U).real
                _dtype = jnp.promote_types(_dtype, self._U.dtype)
                # if _is_hermitian:
                #     _is_hermitian = not np.iscomplex(self._U).any()
            
            # if self._has_spin:
            #     if self._V is not None and not np.isclose(self._V, 0):
            #         warnings.warn("Cannot have V for spinful fermions, setting to None")
            #     self._V = None
            # elif self._V is not None:            
            #     self._V = jnp.asarray(self._V).real
            #     _dtype = jnp.promote_types(_dtype, self._V.dtype)
            if self._V is not None: 
                # this value we don't check, it's just adding densities           
                self._V = jnp.asarray(self._V).real
                _dtype = jnp.promote_types(_dtype, self._V.dtype)

            if self._Vext is not None:
                self._Vext = jnp.asarray(self._Vext).ravel().real
                assert self._Vext.size == n_modes
                _dtype = jnp.promote_types(_dtype, self._Vext.dtype)
                # if _is_hermitian:
                #     _is_hermitian = not np.iscomplex(self._Vext).any()
                        
            self._dtype = _dtype
            self._is_hermitian = _is_hermitian
            
            # assume spin conserving hopping
            max_conn_sizes = [nf*Kmax for nf in self._n_fermions_per_spin]
            self._max_conn_size = sum(max_conn_sizes) + 1 # incl diagonal
            
            
        self._initialized = True
        
    @property
    def max_conn_size(self):
        self._setup()
        return self._max_conn_size

    @property
    def dtype(self):
        self._setup()
        return self._dtype

    @property
    def is_hermitian(self):
        self._setup()
        return self._is_hermitian

    def operator_string(self):
        return f"FermiHubbardJax(hilbert={self.hilbert})"
        
    def get_conn_padded(self, x):
        self._setup()
        assert x.ndim == 2
        if isinstance(x, np.ndarray):
            x = jnp.asarray(x)       
        batch_size = x.shape[0]

        x = x.astype(self.dtype)

        # move things per spin
        x_per_spin = jnp.split(x, self._n_spin_states, axis=-1)
        xp, mels = list(zip(*[move_particles(xs, self._t, nfs, self._edges_list) for xs, nfs in zip(x_per_spin, self._n_fermions_per_spin)]))
        if len(xp) == 2:
            # reconcatenate
            xp = [
                jnp.concatenate(jnp.broadcast_arrays(xp[0], x_per_spin[1][:,None,:]), axis=-1),
                jnp.concatenate(jnp.broadcast_arrays(x_per_spin[0][:,None,:], xp[1]), axis=-1)
            ]
        xp = jnp.concatenate(xp, axis=-2)
        mels = jnp.concatenate(mels, axis=-1) 
        mels = -mels# -t hopping !!!
        
        # diagonal part
        
        mels_diag = jnp.zeros((batch_size,), dtype=self.dtype)
        
        # V -> ni nj, with ni = sum_sigma nisigma
        if self._V is not None:
            mels_diag += _compute_V(x_per_spin, self._V, self._edges)
            # mels_diag += sum(_compute_V(xi, self._V, self._edges) for xi in x_per_spin)
        
        if self._Vext is not None:
            mels_diag += _compute_Vext(self._Vext, x)
        
        # U
        if self._U is not None:
            assert len(x_per_spin) == self._n_spin_states
            mels_diag += _compute_U(self._U, *x_per_spin)
        
        # diag first (!)
        xp = jnp.concatenate([x[:,None,:], xp], axis=-2).astype(x.dtype)
        mels = jnp.concatenate([mels_diag[:,None], mels], axis=-1).astype(self.dtype)
        
        return xp, mels

@partial(jax.jit, static_argnames=("nf",))
def move_particles(x, thop, nf, edges_list): # x must be for a given spin only
    # assert x.ndim == 2
    Kmax = edges_list.shape[-1]
    
    def move_particles_sample(x):
        occ_idxs = jnp.where(x, size=nf)[0]
        # move each particle
        _hopper = partial(xp_and_mel_offdiag_sample, thop, Kmax)
        xp, mels = jax.vmap(_hopper , in_axes=(None, 0, 0), out_axes=0)(x, occ_idxs, edges_list[occ_idxs,:])
        xp = xp.reshape(-1, xp.shape[-1])
        mels = mels.reshape(-1)
        assert xp.shape[-2] == mels.shape[0]
        return xp, mels
    
    return jax.vmap(move_particles_sample)(x)

def xp_and_mel_offdiag_sample(thop, Kmax, x, idx, conn_idxs): # make xp even if not feasible
    # assert conn_idxs.size == Kmax
    allowed = x[idx] != x[conn_idxs]
    xp = x.at[idx].set(0)
    xp = jnp.repeat(xp[None, :], Kmax, axis=0)
    xp = xp.at[jnp.arange(Kmax), conn_idxs].set(1)
    jw = jax.vmap(jw_sample, in_axes=(None, None, 0), out_axes=0)(x, idx, conn_idxs)
    mels = thop*jw
    mels *= allowed
    xp = xp*allowed[:,None] + x[None,:]*(~allowed[:,None]) # to keep fermion number
    return xp, mels


@jax.jit
def jw_sample(x, create_idx, destroy_idx):
    m = jnp.arange(x.size)
    mask_sites_between_smaller = (m < create_idx) & (m >= destroy_idx)
    mask_sites_between_larger = (m > create_idx[..., None]) & (m <= destroy_idx)
    mask_sites_between = mask_sites_between_smaller | mask_sites_between_larger
    even = jnp.sum(mask_sites_between*x) % 2 == 0
    sgn = 2*even-1
    return sgn

# @jax.jit
# def _compute_V(x, V, edges):
#     ni = x[..., edges[:,0]]
#     nj = x[..., edges[:,1]]
#     nij = ni*nj
#     return V*nij.sum(axis=-1)

@jax.jit
def _compute_V(x_per_spin, V, edges):
    # density = sum of all spin densities
    x = sum(x_per_spin) 
    ni = x[..., edges[:,0]]
    nj = x[..., edges[:,1]]
    nij = ni*nj
    return V*nij.sum(axis=-1)
    
@jax.jit
def _compute_U(U, x_up, x_down):
    nij = x_up*x_down
    return U*nij.sum(axis=-1)

@jax.jit
def _compute_Vext(Vext, x):
    return (x*Vext).sum(axis=-1)