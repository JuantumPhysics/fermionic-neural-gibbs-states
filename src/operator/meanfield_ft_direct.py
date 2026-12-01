import netket as nk
import jax
import jax.numpy as jnp
import numpy as np
from fidelity.src.utils import printr
import flax.linen as nn
from typing import Optional, Tuple, Callable, Any


def matrix_init(matrix):
    matrix_re = matrix.real
    matrix_im = matrix.imag
    matrix_reim = jnp.stack([matrix_re, matrix_im], axis=-1)
    def _matrix_init(key, shape, dtype=None):
        if matrix.shape != shape:
            assert shape == matrix_reim.shape, f"matrix_init requires shape to be {matrix_reim.shape}, but got {shape}"
            return matrix_reim.astype(dtype)
        else:
            return matrix.astype(dtype)
    return _matrix_init

class THFModel(nn.Module):
    """ A simple model to compute the log_psi(x) for given x in the THF case.
    """
    hilbert: nk.hilbert.AbstractHilbert
    init_fun: Callable    
    param_dtype: Any = jnp.float64
    seed: int = 0
    
    def setup(self):
        # key = nk.jax.PRNGKey()
        key = jax.random.PRNGKey(self.seed)
        init_vars = self.init_fun(key)
        matrices = []
        for i, mat in enumerate(init_vars):
            shape = mat.shape
            extra_str = ""
            is_cplx = jnp.iscomplexobj(mat)
            if is_cplx:
                shape += (2,) # make real
                extra_str = "_reim"
            matrices.append(
                (
                    is_cplx, 
                    self.param("thf_matrix_" + str(i) + extra_str, matrix_init(mat), shape, self.param_dtype)
                )
            )
        self.matrices = matrices
    
    def __call__(self, x):
        x = x.reshape(-1, self.hilbert.size)
        if not jnp.issubdtype(x.dtype, jnp.integer):        
            x = jnp.isclose(x, 1).astype(jnp.int32)
        
        matrices = []
        for is_cplx, mat in self.matrices:
            if is_cplx:
                mat = jax.lax.complex(mat[..., 0], mat[..., 1])
            matrices.append(mat)
            
        if self.hilbert.spin is None:
            return slater_slpc_tv(matrices, x, self.hilbert)
        else:
            return slater_slpc_hubbard(matrices, x, self.hilbert)        
        

# -----------------------------------------------------------------------------
# QR-helpers
# -----------------------------------------------------------------------------

@jax.jit
def _orthonormalize(Y):
    """Reduced QR: returns Q so that Q^H Q = I."""
    assert Y.ndim == 2, "cannot orthonormalize non-2D array of shape {}".format(Y.shape)
    Q, _ = jnp.linalg.qr(Y, mode="reduced")
    return Q

@jax.jit
def _occupations_from_Y(Y):
    """
    From Y (n_orb x n_occ), form Qd via QR,
    and compute occupations d_i = sum_a |Qd_{i,a}|^2
    """
    assert Y.ndim == 2, "cannot qr non-2D array of shape {}".format(Y.shape)
    Qd, _ = jnp.linalg.qr(Y, mode="reduced")
    d = jnp.sum(jnp.abs(Qd)**2, axis=1)
    return d, Qd

@jax.jit
def _entropy(d):
    """-Tr[d ln d + (1-d) ln(1-d)] for diag(d)."""
    eps = 1e-20
    return -jnp.sum(d * jnp.log(d + eps) + (1 - d) * jnp.log(1 - d + eps))

# -----------------------------------------------------------------------------
# Spinful Hubbard (UHF)
# -----------------------------------------------------------------------------

def fermi_hubbard_mf(hi, graph, *, t=1.0, U=0.0, V_ext=None, beta=None):
    assert hi.spin is not None
    n_up, n_dn = hi.n_fermions_per_spin
    n_orb      = hi.n_orbitals

    # hopping matrix T
    edges = np.array(list(graph.edges()), int)
    tmat = jnp.zeros((n_orb, n_orb))
    tmat = tmat.at[edges[:, 0], edges[:, 1]].set(-t)
    tmat = tmat.at[edges[:, 1], edges[:, 0]].set(-t)

    # external potential vector
    if V_ext is None:
        Vext = jnp.zeros((2 * n_orb,))
    else:
        Vext = jnp.array(V_ext).reshape(-1)

    def init_phi(key):
        # separate random keys for each matrix
        k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
        # orbital rotations
        Yphi_up = jax.random.normal(k1, (n_orb, n_up)) + 1j * jax.random.normal(k2, (n_orb, n_up))
        Yphi_dn = jax.random.normal(k3, (n_orb, n_dn)) + 1j * jax.random.normal(k4, (n_orb, n_dn))
        # occupation parameters
        Yd_up = jax.random.normal(k5, (n_orb, n_up))
        Yd_dn = jax.random.normal(k6, (n_orb, n_dn))
        return (Yphi_up, Yphi_dn, Yd_up, Yd_dn)

    @jax.jit
    def mf_kappa(vars):
        Yphi_up, Yphi_dn, Yd_up, Yd_dn = vars
        # occupations per spin
        d_up, _ = _occupations_from_Y(Yd_up)
        d_dn, _ = _occupations_from_Y(Yd_dn)
        # mean-field Hamiltonians
        K_up = tmat + jnp.diag(U * d_dn) + jnp.diag(Vext[:n_orb])
        K_dn = tmat + jnp.diag(U * d_up) + jnp.diag(Vext[n_orb:])
        # interaction energy shift
        shift = -jnp.sum(U * d_up * d_dn)
        return jnp.stack([K_up, K_dn]), shift

    @jax.jit
    def free_energy(vars):
        Yphi_up, Yphi_dn, Yd_up, Yd_dn = vars

        # 1) build K and shift
        (K_up, K_dn), shift = mf_kappa(vars)

        # 2) get occupations for entropy
        d_up, _ = _occupations_from_Y(Yd_up)
        d_dn, _ = _occupations_from_Y(Yd_dn)

        # 3) build densities purely from Qphi
        Qphi_up = _orthonormalize(Yphi_up)    # (n_orb × n_up)
        Qphi_dn = _orthonormalize(Yphi_dn)    # (n_orb × n_dn)

        E_up = jnp.real(jnp.trace(Qphi_up.T.conj() @ (K_up @ Qphi_up)))
        E_dn = jnp.real(jnp.trace(Qphi_dn.T.conj() @ (K_dn @ Qphi_dn)))

        # 4) entropy + free energy
        S = 0.0 if beta is None else (_entropy(d_up) + _entropy(d_dn))
        return (E_up + E_dn) + shift - (S / beta if beta is not None else 0.0)

    return jax.jit(init_phi), jax.jit(mf_kappa), jax.jit(free_energy)

# -----------------------------------------------------------------------------
# Spinless t-V Hartree-Fock MF
# -----------------------------------------------------------------------------

def tv_hubbard_mf(hi, graph, *, t=1.0, V=0.0, V_ext=None, beta=None):
    assert hi.spin is None
    n_f = hi.n_fermions
    n_orb = hi.n_orbitals

    # hopping and adjacency
    edges = np.array(list(graph.edges()), int)
    hop = jnp.zeros((n_orb, n_orb))
    hop = hop.at[edges[:, 0], edges[:, 1]].set(1.0)
    hop = hop.at[edges[:, 1], edges[:, 0]].set(1.0)
    tmat = -t * hop
    adj = (hop != 0).astype(float)

    # external potential
    if V_ext is None:
        Vext = jnp.zeros((n_orb,))
    else:
        Vext = jnp.array(V_ext).reshape(-1)

    def init_phi(key):
        k1, k2 = jax.random.split(key)
        Yphi = jax.random.normal(k1, (n_orb, n_f))
        Yd = jax.random.normal(k2, (n_orb, n_f))
        return (Yphi, Yd)

    @jax.jit
    def mf_kappa(vars):
        Yphi, Yd = vars
        # occupations and natural orbitals
        d, Qd = _occupations_from_Y(Yd)
        # Hartree term (diagonal)
        av = adj @ d
        H_hart = tmat + jnp.diag(V * av / 2) + jnp.diag(Vext)
        # Fock term (off-diagonal)
        gamma = Qd @ Qd.T
        Fock = -V * (adj * gamma)
        # total K
        K = H_hart + Fock
        # double-count correction
        shift = -0.5 * jnp.sum(V * (d[:, None] * d[None, :]) * adj)
        shift += 0.5 * jnp.sum(V * (gamma * gamma) * adj)
        return K[jnp.newaxis], shift

    @jax.jit
    def free_energy(vars):
        Yphi, Yd = vars

        # 1) build the mean-field Hamiltonian and shift exactly as before
        (K,), shift = mf_kappa(vars)

        # 2) extract occupations + Qd for entropy
        d, Qd       = _occupations_from_Y(Yd)

        # 3) build the density matrix purely from Qphi
        #    ρ = Qphi Qphi^†  ⇒  E = Tr[ρ K] = Tr[Qphi^† K Qphi]
        Qphi       = _orthonormalize(Yphi)     # (n_orb × n_f)
        E          = jnp.real(jnp.trace(Qphi.T @ (K @ Qphi)))

        # 4) entropy + free energy
        S = 0.0 if beta is None else _entropy(d)
        return E + shift - (S / beta if beta is not None else 0.0)

    return jax.jit(init_phi), jax.jit(mf_kappa), jax.jit(free_energy)

# -----------------------------------------------------------------------------
# Factory
# -----------------------------------------------------------------------------

def get_hubbard_mf(hi, graph, *, t=1.0, V=0.0, U=0.0, V_ext=None, beta=None):
    if hi.spin is not None:
        printr(f"Hubbard-MF (U={U}, beta={beta})", flush=True)
        return fermi_hubbard_mf(hi, graph, t=t, U=U, V_ext=V_ext, beta=beta)
    else:
        printr(f"t-V-MF HF (V={V}, beta={beta})", flush=True)
        return tv_hubbard_mf(hi, graph, t=t, V=V, V_ext=V_ext, beta=beta)
    
    
# -----------------------------------------------------------------------------
# Slater Determinant Evaluation
# -----------------------------------------------------------------------------


def slater_slpc_tv(vars, occ, hilbert):
    """
    Compute Slater amplitudes for spinless (tv) model.
    vars: tuple/list (Yphi, Yd) from init_phi
    occ: array of shape (batch, n_orb) with 0/1 occupancy
    returns: complex array (batch,) of determinants
    """
    # Unpack orbital rotation matrix
    if isinstance(vars, (list, tuple)):
        Yphi = vars[0]
    else:
        Yphi = vars
    # single-particle orbitals: shape (n_orb, n_occ)
    Qi = _orthonormalize(Yphi)
    # determinant over occupied rows
    def det_fn(x):
        idx = jnp.where(x == 1, size=hilbert.n_fermions)[0]
        M = Qi[idx, :]
        return nk.jax.logdet_cmplx(M)
    return jax.vmap(det_fn)(occ)


def slater_slpc_hubbard(vars, occ, hilbert):
    """
    Compute Slater amplitudes for spinful Hubbard model.
    vars: tuple/list (Yphi_up, Yphi_dn, Yd_up, Yd_dn)
    occ: array of shape (batch, 2*n_orb) [up then dn]
    returns: complex array (batch,) of determinants product
    """
    # Unpack orbital rotation matrices for each spin
    Yphi_up, Yphi_dn = vars[0], vars[1]
    # single-particle orbitals: shape (n_orb, n_occ)
    Qi_up = _orthonormalize(Yphi_up)
    Qi_dn = _orthonormalize(Yphi_dn)
    n_orb = Qi_up.shape[0]
    # determinant over occupied rows in each sector
    def det_fn(x):
        x_up = x[:n_orb]
        x_dn = x[n_orb:]
        idx_up = jnp.where(x_up == 1, size=hilbert.n_fermions_per_spin[0])[0]
        idx_dn = jnp.where(x_dn == 1, size=hilbert.n_fermions_per_spin[1])[0]
        M_up = Qi_up[idx_up, :]
        M_dn = Qi_dn[idx_dn, :]
        return nk.jax.logdet_cmplx(M_up) + nk.jax.logdet_cmplx(M_dn)
    return jax.vmap(det_fn)(occ)


# -----------------------------------------------------------------------------
# Sanity Checks and Exact Fermi Filling
# -----------------------------------------------------------------------------


import jaxopt


def check_particle_number_spinless(Yd, expected_n, tol=1e-6):
    """
    Verifies that sum of occupations from Yd equals expected particle number.
    """
    try:
        d, _ = _occupations_from_Y(Yd)
        total = float(jnp.sum(d))
        printr(f"[check_particle_number_spinless] Sum occupations = {total:.6f}, expected = {expected_n}")
        if abs(total - expected_n) > tol:
            printr(f"  Warning: particle number off by {total - expected_n:.6e}")
    except Exception as e:
        printr(f"[check_particle_number_spinless] FAILED: {e}")


def check_particle_number_spinful(Yd_up, Yd_dn, expected_up, expected_dn, tol=1e-6):
    """
    Verifies that sum of occupations for each spin equals expected counts.
    """
    try:
        d_up, _ = _occupations_from_Y(Yd_up)
        d_dn, _ = _occupations_from_Y(Yd_dn)
        total_up = float(jnp.sum(d_up))
        total_dn = float(jnp.sum(d_dn))
        printr(f"[check_particle_number_spinful] Up sum = {total_up:.6f}, expected = {expected_up}")
        printr(f"[check_particle_number_spinful] Dn sum = {total_dn:.6f}, expected = {expected_dn}")
        if abs(total_up - expected_up) > tol:
            printr(f"  Warning: up count off by {total_up - expected_up:.6e}")
        if abs(total_dn - expected_dn) > tol:
            printr(f"  Warning: dn count off by {total_dn - expected_dn:.6e}")
    except Exception as e:
        printr(f"[check_particle_number_spinful] FAILED: {e}")


def compare_free_energy_spinless(vars, hi, graph, t, V, V_ext, beta):
    """
    Computes and prints free energy from QR ansatz vs exact Fermi filling.
    Requires jaxopt.
    """
    try:
        # QR ansatz
        _, mf_kappa, free_energy = get_hubbard_mf(hi, graph, t=t, V=V, V_ext=V_ext, beta=beta)
        F_qr = float(free_energy(vars))
        printr(f"[compare_free_energy_spinless] QR free energy = {F_qr:.6f}")
        # exact filling
        (K,), shift = mf_kappa(vars)
        eigs, Umat = jnp.linalg.eigh(K)
        # find mu via bisection
        def total_n(mu):
            return jnp.sum(1/(jnp.exp(beta*(eigs - mu)) + 1.0))
        mu = jaxopt.Bisection(
            lambda m: total_n(m) - hi.n_fermions,
            lower=float(eigs.min()) - 10.0,
            upper=float(eigs.max()) + 10.0
        ).run().params
        d_exact = 1/(jnp.exp(beta*(eigs - mu)) + 1.0)
        E_exact = float(jnp.dot(d_exact, eigs))
        S_exact = float(-jnp.sum(d_exact*jnp.log(d_exact+1e-20) + (1-d_exact)*jnp.log(1-d_exact+1e-20)))
        F_exact = E_exact + float(shift) - S_exact/beta
        printr(f"[compare_free_energy_spinless] Exact free energy = {F_exact:.6f}, diff = {F_qr - F_exact:.6e}")
    except Exception as e:
        printr(f"[compare_free_energy_spinless] FAILED: {e}")


def compare_free_energy_spinful(vars, hi, graph, t, U, V_ext, beta):
    """
    Compares QR ansatz vs exact HF filling for spinful Hubbard.
    """
    try:
        # QR ansatz
        _, mf_kappa, free_energy = get_hubbard_mf(hi, graph, t=t, U=U, V_ext=V_ext, beta=beta)
        F_qr = float(free_energy(vars))
        printr(f"[compare_free_energy_spinful] QR free energy = {F_qr:.6f}")
        # exact filling per spin
        (K_up, K_dn), shift = mf_kappa(vars)
        # up
        eigs_up, _ = jnp.linalg.eigh(K_up)
        def total_up(mu): return jnp.sum(1/(jnp.exp(beta*(eigs_up - mu)) + 1.0))
        mu_up = jaxopt.bisection(lambda m: total_up(m) - hi.n_fermions_per_spin[0],
                                 lower=float(eigs_up.min()) - 10.0,
                                 upper=float(eigs_up.max()) + 10.0).run().params
        d_up = 1/(jnp.exp(beta*(eigs_up - mu_up)) + 1.0)
        E_up = float(jnp.dot(d_up, eigs_up))
        # dn
        eigs_dn, _ = jnp.linalg.eigh(K_dn)
        def total_dn(mu): return jnp.sum(1/(jnp.exp(beta*(eigs_dn - mu)) + 1.0))
        mu_dn = jaxopt.Bisection(fun=lambda m: total_dn(m) - hi.n_fermions_per_spin[1],
                                 lower=float(eigs_dn.min()) - 10.0,
                                 upper=float(eigs_dn.max()) + 10.0).params
        d_dn = 1/(jnp.exp(beta*(eigs_dn - mu_dn)) + 1.0)
        E_dn = float(jnp.dot(d_dn, eigs_dn))
        S_exact = float(-jnp.sum(d_up*jnp.log(d_up+1e-20)+(1-d_up)*jnp.log(1-d_up+1e-20))
                        - jnp.sum(d_dn*jnp.log(d_dn+1e-20)+(1-d_dn)*jnp.log(1-d_dn+1e-20)))
        F_exact = (E_up + E_dn) + float(shift) - S_exact/beta
        printr(f"[compare_free_energy_spinful] Exact free energy = {F_exact:.6f}, diff = {F_qr - F_exact:.6e}")
    except Exception as e:
        printr(f"[compare_free_energy_spinful] FAILED: {e}")


# -----------------------------------------------------------------------------
# Optimization Routine (SCF via JAXopt)
# -----------------------------------------------------------------------------
from jaxopt import ScipyMinimize

def optimize_spinless_mf(hi, graph, t=1.0, V=0.0, V_ext=None, beta=None,
                         key=jax.random.PRNGKey(0), maxiter=100, tol=1e-6):
    """
    Optimize the spinless mean-field free energy via BFGS to convergence.

    Returns:
      vars_opt: tuple (Yphi, Yd) of optimized matrices
    """
    # get the routines
    init_phi, mf_kappa, free_energy = tv_hubbard_mf(
        hi, graph, t=t, V=V, V_ext=V_ext, beta=beta
    )
    # initial guess
    vars0 = init_phi(key)
    # set up the optimizer
    solver = ScipyMinimize(fun=free_energy,
                            method="BFGS",
                            tol=tol,
                            maxiter=maxiter)
    # run optimization
    result = solver.run(vars0)
    vars_opt = result.params
    printr(f"[optimize_spinless_mf] Converged in {result.state.iter_num} iterations; Free energy = {float(free_energy(vars_opt)):.6f}")
    return vars_opt

# -----------------------------------------------------------------------------
# Full Spinless MF Verification
# -----------------------------------------------------------------------------

def full_verify_spinless(hi, graph, t=1.0, V=0.0, V_ext=None, beta=None,
                         key=jax.random.PRNGKey(0)):
    """
    Runs SCF optimization, then compares QR ansatz vs exact free energy.
    """
    # optimize
    vars_opt = optimize_spinless_mf(hi, graph, t=t, V=V, V_ext=V_ext, beta=beta, key=key)
    # check particle number
    Yphi, Yd = vars_opt
    check_particle_number_spinless(Yd, hi.n_fermions)
    # compare energies
    compare_free_energy_spinless(vars_opt, hi, graph, t, V, V_ext, beta)
    return vars_opt
