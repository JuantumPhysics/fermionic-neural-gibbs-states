import netket as nk
import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class
import copy
from functools import partial
from collections import defaultdict
import matplotlib.pyplot as plt
import jaxopt
import itertools
from fidelity.src.utils import printr

@jax.jit
def _orthonormalize_orbitals(phi):
    assert phi.ndim == 2, f"got {phi.shape}"
    Sorbs = phi @ phi.conj().T # sum over sites
    U = jax.numpy.linalg.cholesky(Sorbs)
    # S = U @ U.H
    Uinv = jnp.linalg.inv(U)
    phi = Uinv @ phi
    # we want U phi phi.H U.H = 1
    return  phi

@jax.jit
def jw_hopping(occ, move):
    r""" NOW ALSO CHECKS THE OCCUPATION CORRECTNESS (!)"""
    assert move.size == 2
    move = move.ravel()
    move = jnp.sort(move)
    i, j = move
    m = jnp.arange(occ.shape[-1])
    mask_sites_between= (m > i) & (m < j) 
    even = jnp.sum(mask_sites_between*occ, axis=-1) % 2 == 0
    sgn = 2*even-1
    valid = occ[...,i] != occ[...,j] # must be hoppable
    return sgn*valid, valid

@jax.jit
def _compute_max_nz(mask):
    assert mask.ndim == 3
    return jnp.max(jnp.sum(mask, axis=-2))
    

def _sparsify_kappa(kappa, *, cutoff):
    r""" THIS DOES NOT TAKE INTO ACCOUNT THE DIAGONAL (!)"""
    # sparsity = max number of non zero elements per row
    nz = ~jnp.isclose(kappa, 0, atol=cutoff)
    diag_idxs = jnp.diag_indices(kappa.shape[-1]) 
    nz = nz.at[:, diag_idxs[0],diag_idxs[1]].set(False) # then we will ignore those below (!)        
    # print("nz = ", nz)
    k = _compute_max_nz(nz)
    diag = jax.vmap(jnp.diag)(kappa)
    def _offdiag_mat_to_sparse(mat, nz_mask):
        r""" the form is taken to be f^\dagger_i f_j, so we want all i for a given j. """
        assert mat.shape == nz_mask.shape
        assert mat.ndim == 2
        mat = mat.T
        nz_mask = nz_mask.T
        # remove the diagonal to avoid double counting
        # make sure we don't get the diagonal again my removing it from the mas
        row_idxs = jax.vmap(lambda mask_col: jnp.nonzero(mask_col, size=k, fill_value=-1))(nz_mask)
        assert len(row_idxs) == 1
        row_idxs = row_idxs[0]
        valid_mask = row_idxs != -1
        row_idxs = row_idxs*valid_mask # put -1 to 0
        mels = jax.vmap(lambda idxs, mat_col, mask: mat_col[idxs]*mask)(row_idxs, mat, valid_mask) # make sure spurious indices give 0
        return row_idxs, mels
    return (diag, *jax.vmap(_offdiag_mat_to_sparse)(kappa, nz)) # vmap over spin

@register_pytree_node_class
class MFFermionHamiltonian2ndJax(nk.operator.DiscreteJaxOperator):
    r""" Mean field Hamiltonian in the occupation number basis (SPIN CONSERVING (!))"""
    def __init__(self, hilbert, kappa, constant=0., dtype=None, cutoff=1e-10): # in the mean field each particle is independent (!)
        super().__init__(hilbert)
        self._dtype = dtype
        self._kappa = kappa
        self._kappaT_sparse = None
        self._constant = constant
        self._cutoff = cutoff
        self._initialized = False
        
    def __repr__(self):
        return f"MeanFieldOperatorJax(hilbert={self.hilbert})"
    
    def _setup(self):
        if not self._initialized:
            if isinstance(self._kappa, (tuple, list)):
                assert all((k.ndim == 2) for k in self._kappa)
                self._kappa = jnp.stack(self._kappa, axis=0)
            self._kappa = jnp.asarray(self._kappa, dtype=self._dtype)
            assert self._kappa.shape == (self.hilbert.n_spin_subsectors, self.hilbert.n_orbitals, self.hilbert.n_orbitals), f"kappa={self._kappa.shape}"
            if self._dtype is None:
                self._dtype = jnp.promote_types(self._kappa, self._constant)
            for k in self._kappa:
                assert jnp.allclose(k, k.conj().T), "kappa is not hermitian" # we will only use one part (!)
            self._kappaT_sparse = _sparsify_kappa(self._kappa, cutoff=self._cutoff)
            # print(self._kappaT_sparse)
        self._initialized = True
        
    def _reset_caches(self):
        self._kappa = None
        self._initialized = False
        
    @property
    def is_hermitian(self):
        self._setup()
        _is_hermitian = jax.vmap(lambda k: jnp.allclose(k, k.conj().T))(self._kappa).all()
        return bool(_is_hermitian)
        
    @property
    def sparsity(self):
        self._setup()
        return self._kappaT_sparse[1].shape[-1]
    
    @property
    def max_conn_size(self):
        x = self.hilbert.random_state(jax.random.PRNGKey(0), size=2)
        return self.get_conn_padded(x)[1].shape[-1]
        
    @property
    def kappa(self):
        return self._kappa
    
    @kappa.setter
    def kappa(self, v):
        self._kappa = v
        self._reset_caches()

    @property
    def constant(self):
        return self._constant
    
    @constant.setter
    def constant(self, v):
        self._constant = v
        self._reset_caches()
    
    def tree_flatten(self):
        self._setup()
        array_data = [self._kappa, self._constant, self._kappaT_sparse]
        struct_data = {
            "hilbert" : self.hilbert,
            "dtype" : self._dtype,
        }
        return array_data, struct_data
    
    @classmethod
    def tree_unflatten(cls, struct_data, array_data):
        hilbert = struct_data['hilbert']
        dtype = struct_data['dtype']
        kappa, constant, kappa_sparse = array_data
        obj = cls(hilbert, kappa, constant=constant)
        obj._dtype = dtype
        obj._kappaT_sparse = kappa_sparse
        obj._initialized = True
        return obj

    @property
    def dtype(self):
        """The dtype of the operator's matrix elements ⟨σ|Ô|σ'⟩."""
        return self._dtype
        
    def get_conn_padded(self, x):
        self._setup()
        x = x.reshape(-1, x.shape[-1])
        # for once and for all
        if jnp.issubdtype(x.dtype, jnp.integer):
            occ = x == 1
        else:
            occ = jnp.isclose(x, 1, atol=1e-2)

        # we do the diagonal separately
        # no JW signs here
        assert self._kappa.ndim == 3    
        
        kappa_diag, row_idxs, kappaT_sparse = self._kappaT_sparse
        
        mels_diag = jax.vmap(_diag_sample, in_axes=(0, None))(occ, kappa_diag)
        mels_diag += self.constant
        assert mels_diag.shape == (x.shape[0], 1), f"got {mels_diag.shape}"
        xp = [x[:,None,:]]
        mels = [mels_diag]
        
        for sector in range(self.hilbert.n_spin_subsectors):
            # vmap over the samples
            xp_off_diag, mels_off_diag = jax.vmap(lambda xi: _jw_sample_and_xp_off_diag(xi, row_idxs[sector], kappaT_sparse[sector], nf=self.hilbert.n_fermions_per_spin[sector], n_orbitals=self.hilbert.n_orbitals, spin_sector=sector))(occ)
            xp.append(xp_off_diag)
            mels.append(mels_off_diag)
        xp = jnp.concatenate(xp, axis=-2)
        mels = jnp.concatenate(mels, axis=-1)
        return xp.astype(x.dtype), mels.astype(self.dtype)
    
    def meanfield_spectrum(self, return_eigenvectors=False):
        # this is up to the shift (!!!)
        if return_eigenvectors:
            # vmap spin
            eigw, eigv = jax.vmap(jnp.linalg.eigh)(self._kappa) 
            eigv = jnp.swapaxes(eigv, -2, -1) # convention
            return eigw, eigv
        else:
            return jax.vmap(jnp.linalg.eigvalsh)(self._kappa)
    
    def meanfield_gs(self, return_eigenvectors=False):
        eigw = self.meanfield_spectrum(return_eigenvectors=return_eigenvectors)
        if return_eigenvectors:
            eigw, eigv = eigw
            eigw, eigv = list(zip(*[(w[:nf].sum(), v[:nf,:]) for nf, w, v in zip(self.hilbert.n_fermions_per_spin, eigw, eigv)]))
            E = sum(eigw) + self._constant
            return E, eigv
        else:
            return sum([w[:nf].sum() for nf, w in zip(self.hilbert.n_fermions_per_spin, eigw)]) + self._constant

    def chemical_potential(self, beta):
        eigw = self.meanfield_spectrum(return_eigenvectors=False)
        def F(mu):
            fd = fermi_dirac_distribution(eigw, beta, mu=mu)
            return jnp.sum(fd) - self.hilbert.n_fermions        
        bisec = jaxopt.Bisection(optimality_fun=F, lower=-1000, upper=1000, tol=1e-12, maxiter=10000)
        mu = bisec.run().params
        return mu

    def fermi_dirac_distribution(self, beta):
        eigw = self.meanfield_spectrum(return_eigenvectors=False)
        mu = self.chemical_potential(beta)
        return fermi_dirac_distribution(eigw, beta, mu=mu)

    def meanfield_thermal_energy(self, beta, enumerate=True):
        eigw = self.meanfield_spectrum(return_eigenvectors=False)
        assert eigw.shape == (self.hilbert.n_spin_subsectors, self.hilbert.n_orbitals)
        # print("eigv spectrum:", eigw.shape)
        if enumerate:
            # ADJUST THIS TO INCLUDE SPIN!!!
            eigw = eigw.ravel() # first up spins, then down spins, so adjust the combinations if there is spin
            if self.hilbert.n_spin_subsectors > 1:
                combinations = None
                for s in range(self.hilbert.n_spin_subsectors):
                    combinations = combine_combinations(
                        combinations,
                        np.array(list(itertools.combinations(np.arange(self.hilbert.n_orbitals)+self.hilbert.n_orbitals*s, r=self.hilbert.n_fermions_per_spin[s])))
                    )
            else:
                combinations = np.array(list(itertools.combinations(np.arange(self.hilbert.size), r=self.hilbert.n_fermions)))
            energies = jax.vmap(lambda idxs: eigw[idxs].sum())(combinations)
            energies = energies.ravel()
            assert energies.size == combinations.shape[0]
            log_probs = -beta*energies
            log_Z = nk.jax.logsumexp_cplx(log_probs)
            log_probs -= log_Z
            Etot = jnp.exp(nk.jax.logsumexp_cplx(log_probs, b=energies))
            return Etot + self._constant
        else:
            mu = self.chemical_potential(beta)
            # fermi dirac distribution
            fd = fermi_dirac_distribution(eigw, beta, mu=mu)
            return jnp.sum(eigw*fd) + self._constant
        
        
def combine_combinations(comb1, comb2):
    if comb1 is None:
        return comb2
    comb = np.concatenate([
        np.repeat(comb1, comb2.shape[0], axis=0),
        np.tile(comb2, (comb1.shape[0],1)),
    ], axis=-1)
    return comb
    
        
@jax.jit
def fermi_dirac_distribution(energies, beta, mu=0):
    return 1/(jnp.exp(beta*(energies-mu)) + 1)

@jax.jit
def _diag_sample(occ, kappa_diag):
    assert kappa_diag.ndim == 2, f"got {kappa_diag.shape}"
    kappa_diag = jnp.concatenate(list(kappa_diag))
    mels_diag = jnp.sum(kappa_diag*occ)
    return mels_diag.reshape(1)
    
@partial(jax.jit, static_argnames=("nf", "nf", "n_orbitals", "spin_sector"))
def _jw_sample_and_xp_off_diag(occ, row_idxs, kappaT_sparse, *, nf, n_orbitals, spin_sector=0):
    assert occ.ndim == 1
    
    start_idx = n_orbitals*spin_sector
    end_idx = start_idx + n_orbitals
    
    # we only care about moving within spin sectors
    col_idxs = jnp.where(occ[start_idx:end_idx], size=nf)[0] # shape (nf,)
    
    def _handle_occ(occ_idx):
        hop_idxs = row_idxs[occ_idx,:]
        kappas = kappaT_sparse[occ_idx,hop_idxs]
        moves = jnp.stack([jnp.repeat(occ_idx, hop_idxs.size), hop_idxs], axis=-1) + start_idx
        jw_signs, valid = jax.vmap(jw_hopping, in_axes=(None, 0))(occ, moves)
        # jax.debug.print("jw_signs = {jw_signs}", jw_signs=jw_signs)
        # jax.debug.print("kappas = {kappas}", kappas=kappas)
        # jax.debug.print("moves = {moves}", moves=moves)
        
        mels = jw_signs*kappas
        xp = jax.vmap(lambda move: occ.copy().at[move].apply(_flip))(moves)
        # now correct: 0 mels must have the original x!!!
        xp = valid[:,None]*xp + (~valid[:,None])*occ[None,:]
        return xp, mels
    
    xp, mels = jax.vmap(_handle_occ)(col_idxs)
    mels = mels.reshape(-1)
    xp = xp.reshape(*mels.shape, xp.shape[-1])
    return xp, mels

@jax.jit
def _flip(occ):
    return ~occ

def fermi_hubbard_mf(hi, graph, *, t=1, U=0, V_ext=None, restricted=True, generalized=False):
    assert hi.spin is not None, "fermi hubbard is spinful!"
    n_per_spin = hi.n_fermions_per_spin
    n_up, n_dn = n_per_spin
    n_orbitals = hi.n_orbitals
    n_spin_states = hi.n_spin_subsectors
    assert n_spin_states == 2
    
    edges = np.array(list(graph.edges()), dtype=int)
    assert edges.shape[-1] == 2
    tmat = np.zeros((n_orbitals, n_orbitals), dtype=np.float64)
    # make the t matrix for the orbitals, for a single spin type here
    tmat[edges[:,0], edges[:,1]] = -t
    tmat[edges[:,1], edges[:,0]] = -t # make + h.c.
    # tmat += tmat.T # make symmetric
    
    if V_ext is not None:
        if callable(V_ext):
            V_ext = jnp.array([V_ext(u) for u in range(hi.size)])
        assert V_ext.size == hi.size
    
    def _init_mf(key, dtype=jnp.complex128):
        if restricted:
            n = max(n_per_spin)
            shape=(n, hi.n_orbitals)
        elif generalized:
            shape=(hi.n_fermions, hi.size)
        else:
            shape=(hi.n_fermions, hi.n_orbitals)
        slatermat = jax.random.normal(key, shape=shape, dtype=dtype)
        slatermat /= jnp.linalg.norm(slatermat, axis=-1, keepdims=True)
        return slatermat
    
    def _reshape_and_pad_slatermat(slatermat, normalize=True, orthonormalize=True):
        # normalize the orbitals
        if normalize:
            norm = jnp.linalg.norm(slatermat, axis=-1, keepdims=True)
            slatermat /= norm
        if restricted:
            assert slatermat.shape[0] == max(n_per_spin)
            phi_up = slatermat[:n_up,:]
            phi_dn = slatermat[:n_dn,:]
            shape = (max(n_per_spin), hi.n_orbitals)
        elif generalized:
            assert slatermat.shape[-2:] == (hi.n_fermions, hi.size)
            return _orthonormalize_orbitals(slatermat) if orthonormalize else slatermat
        else:
            shape = (hi.n_fermions, hi.n_orbitals)
            assert slatermat.shape[0] == hi.n_fermions
            phi_up, phi_dn = jnp.split(slatermat, [n_up], axis=0)
            assert phi_up.shape[0] == n_up
            assert phi_dn.shape[0] == n_dn

        if orthonormalize:
            phi_up = _orthonormalize_orbitals(phi_up)
            phi_dn = _orthonormalize_orbitals(phi_dn)
        phi_up = _pad_to_shape(phi_up, shape)
        phi_dn = _pad_to_shape(phi_dn, shape)
        return jnp.stack([phi_up, phi_dn], axis=0)
    
    r"\kappa_{i, j, \sigma}(\Phi) = -\thop \delta_{(i, j) \in \mathcal{E}} +  \delta_{i,j} \left(U \expval{n_{i, -\sigma}}_\Phi + \Esh(\Phi)/\abs{\mathcal{V}}\right)"
    def _mf_kappa(phi):
        # print("phi = ", phi.shape)
        # put sigma in front for broadcasting
        # we separately solve for spin up and spin down

        # compute the predicted density with the occupied orbitals (per spin separately)
        # sum over the particles
        if not generalized:
            if phi.ndim == 2:
                phi = _reshape_and_pad_slatermat(phi)
            assert phi.ndim == 3, f"got {phi.shape}"
            assert phi.shape[0] == n_spin_states
            assert phi.shape[-1] == n_orbitals
            phi_up, phi_dn = phi
        else:
            assert phi.ndim == 2, f"got {phi.shape}"
            assert phi.shape == (hi.n_fermions, hi.size)
            phi_up, phi_dn = jnp.split(phi, 2, axis=-1)
    
        number_up = jnp.sum(jnp.abs(phi_up)**2, axis=0) # sum over orbitals
        number_dn = jnp.sum(jnp.abs(phi_dn)**2, axis=0)
        
        kappa_up = tmat + jnp.diag(U*number_dn)
        kappa_dn = tmat + jnp.diag(U*number_up)
    
        Eshift = -U*number_up*number_dn # per site
        Eshift = jnp.sum(Eshift) # sum over the sites
        
        if V_ext is not None:
            kappa_up += jnp.diag(V_ext[:hi.n_orbitals])
            kappa_dn += jnp.diag(V_ext[hi.n_orbitals:])
                
        kappa = jnp.stack([kappa_up, kappa_dn], axis=0)
        return kappa, Eshift
    
    def _mf_energy(slatermat):
        phi = _reshape_and_pad_slatermat(slatermat)
        kappa, Eshift = _mf_kappa(phi)
        # print("kappa phi = ", kappa.shape, phi.shape)
        if generalized:
            raise ValueError("Generalized mean-field orbitals are not supported")
            assert kappa.shape == (hi.n_spin_subsectors, hi.n_orbitals, hi.n_orbitals), f"kappa = {kappa.shape}"
            assert phi.shape == (hi.n_fermions, hi.size), f"phi = {phi.shape}"
            # print(phi.shape)
            # sum over the particles
            hop_mat = jnp.einsum('ai,aj->ij', phi, phi.conj())
            # print(hop_mat.shape)
            kappa_large = jax.scipy.linalg.block_diag(*list(kappa))
            E = jnp.einsum('ij,ij->', kappa_large, hop_mat)
            E += Eshift
        else:
            assert kappa.shape[0] == phi.shape[0] == n_spin_states, f"kappa, phi = {kappa.shape}, {phi.shape}"
            assert kappa.shape[1] == kappa.shape[2] == phi.shape[2], f"kappa, phi = {kappa.shape}, {phi.shape}"
            assert phi.shape[2] == n_orbitals, f"kappa, phi = {kappa.shape}, {phi.shape}"
            hop_mat = jnp.einsum('sai,saj->sij', phi, phi.conj())
            assert kappa.shape == hop_mat.shape, f"kappa, hop_mat = {kappa.shape}, {hop_mat.shape}"
            Es = jnp.einsum('sij,sij->s', kappa, hop_mat)
            assert Es.size == n_spin_states
            E = jnp.sum(Es)
            E += Eshift
        return E
            
    return _init_mf, _mf_kappa, _mf_energy

@partial(jax.jit, static_argnames=("mf_energy",))
def mf_energy_hessian(mf_energy, slatermat):
    return jax.hessian(mf_energy, argnums=0, holomorphic=True)(slatermat)
    

@partial(jax.jit, static_argnames=("shape",))
def _pad_to_shape(mat, shape):
    assert mat.ndim == len(shape)
    mat_shape = mat.shape
    padding = np.zeros((2, mat.ndim), dtype=int)
    # 0 in front
    padding[1, :] = np.array(shape) - mat_shape
    padding = tuple([tuple(sh) for sh in padding.T])
    return jnp.pad(mat, padding)
  
def get_hubbard_mf(hi, graph, t=1, V=0, U=0, V_ext=None, **kwargs):
    if hi.spin is not None:
        printr(f"Taking spinful mean-field Fermi Hubbard model (U={U})", flush=True)
        return fermi_hubbard_mf(hi, graph, t=t, U=U, V_ext=V_ext, **kwargs)
    else:
        printr(f"Taking spinless mean-field t-V model (V={V})", flush=True)
        return tv_hubbard_mf(hi, graph, t=t, V=V, V_ext=V_ext)


def tv_hubbard_mf(hi, graph, *, t=1, V=0, V_ext=None):
    assert hi.spin is None, "tv hubbard is spinless!"
    n_fermions = hi.n_fermions
    n_orbitals = hi.n_orbitals
    
    edges = np.array(list(graph.edges()), dtype=int)
    assert edges.shape[-1] == 2
    
    adj_mat = np.zeros((graph.n_nodes, graph.n_nodes), dtype=bool)
    for u, v in edges:
        adj_mat[u, v] = True
        adj_mat[v, u] = True
        
    if V_ext is not None:
        if callable(V_ext):
            V_ext = jnp.array([V_ext(u) for u in range(hi.size)])
        assert V_ext.size == hi.size
        
    
    hopmat = np.zeros((n_orbitals, n_orbitals), dtype=np.float64)
    # make the t matrix for the orbitals, for a single spin type here
    hopmat[edges[:,0], edges[:,1]] = 1
    hopmat[edges[:,1], edges[:,0]] = 1 # make + h.c.
    tmat = -t*hopmat
    
    def _init_mf(key, dtype=jnp.complex128):
        slatermat = jax.random.normal(key, shape=(n_fermions, hi.n_orbitals), dtype=dtype)
        slatermat /= jnp.linalg.norm(slatermat, axis=-1, keepdims=True)
        return slatermat
    
    def _reshape_and_pad_slatermat(phi, normalize=True, orthonormalize=True):
        # normalize the orbitals
        if normalize:
            norm = jnp.linalg.norm(phi, axis=-1, keepdims=True)
            phi /= norm
        assert phi.shape[0] == n_fermions
        if orthonormalize:
            phi = _orthonormalize_orbitals(phi)
        return phi[None,...] # spin axis
    
    def _mf_kappa(phi):
        # put sigma in front for broadcasting
        # we separately solve for spin up and spin down
        if phi.ndim == 2:
            phi = _reshape_and_pad_slatermat(phi)
        assert phi.ndim == 3, f"got {phi.shape}"
        assert phi.shape[-1] == n_orbitals
        phi = phi.squeeze(0)

        number = jnp.sum(jnp.abs(phi)**2, axis=0) # sum over orbitals
        # jax.debug.print("number = {number}", number=number)
        
        # \sum_{<i,j>} ni <nj> = \sum_{i,j} ni A_ij <nj> /2
        # = \sum_i n_i [\sum_j A_ij <nj>] /2 (avoid double counting)
        av_nj = jnp.sum(number[None,:]*adj_mat, axis=-1) # sum over the connected j (diagonal(!))
        kappa = tmat + jnp.diag(V*av_nj/2)
        # av_nj = jnp.sum(number[None,:]*adj_mat, axis=-1) # sum over the connected j (diagonal(!))
        # kappa = tmat + jnp.diag(V*av_nj/2)
        if V_ext is not None:
            kappa += jnp.diag(V_ext)

        # tricky factor
        # print("kappa_extra:")
        # im = plt.matshow(kappa_extra.real)
        # plt.colorbar(im)
        # plt.show()
        
    
        # \sum_{<i,j>} <ni><nj> = \sum_{ij} <ni> <nj> A_ij
        # \sum_i <ni> [\sum_j A_ij <nj>]
        # av_ninj = jnp.sum(number * av_nj) /2 # sum over sites
        # Eshift = -V*av_ninj 

        # term is different now
        extra_term = jnp.abs(phi.conj().T @ phi)**2 
        extra_term = V*jnp.sum(extra_term * adj_mat) / 2
        # jax.debug.print("extra_term = {extra_term}", extra_term=extra_term)
        # diff = Eshift + extra_term
        # jax.debug.print("diff = {diff}", diff=diff)
        # Eshift -= diff
        Eshift = -extra_term
                
        kappa = kappa[None,...]
        return kappa, Eshift
    
    
    def _mf_energy(slatermat):
        phi = _reshape_and_pad_slatermat(slatermat)
        kappa, Eshift = _mf_kappa(phi)
        assert kappa.shape[1] == kappa.shape[2] == phi.shape[2], f"kappa, phi = {kappa.shape}, {phi.shape}"
        assert phi.shape[2] == n_orbitals, f"kappa, phi = {kappa.shape}, {phi.shape}"
        hop_mat = jnp.einsum('sai,saj->sij', phi, phi.conj())
        assert kappa.shape == hop_mat.shape, f"kappa, hop_mat = {kappa.shape}, {hop_mat.shape}"
        Es = jnp.einsum('sij,sij->s', kappa, hop_mat)
        E = jnp.sum(Es)
        E += Eshift
        return E
            
    return _init_mf, _mf_kappa, _mf_energy