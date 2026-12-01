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
import warnings
try:
    from netket.hilbert import SpinOrbitalFermions
except ImportError:
    from netket.experimental.hilbert import SpinOrbitalFermions
from netket.utils.types import NNInitFunc, DType
import netket.jax as nkjax
from netket.utils import HashableArray
from src.utils import printr, insert_and_broadcast_axis, safe_log
from src.models.utils import default_kernel_init, matrix_to_init, logdetexp_cmplx, sum_in_logspace
# from src.operator.meanfield import fermi_dirac_distribution
# from src.models.standard_backflow import StandardBackflow, StandardBackflowOrbitals

def noisy_identity_thermal_init(std=1e-3, symmetric=False):
    def _noisy_identity_thermal_init(key, shape, dtype):
        mat = identity_thermal_init(key, shape, dtype, symmetric=symmetric)
        mat += (jax.random.normal(key, shape, dtype=dtype)*std).astype(dtype)
        return mat
    return _noisy_identity_thermal_init

def identity_thermal_init(key, shape, dtype, symmetric=False):
    assert shape[-2] == shape[-1]
    assert len(shape) == 2
    if symmetric:
        eye = jnp.eye(shape[-1], dtype=dtype)
        triu_idxs = jnp.triu_indices_from(eye, k=0)
        return eye[triu_idxs[0], triu_idxs[1]]
    else:
        return jnp.eye(shape[-1], dtype=dtype)
        # return jnp.broadcast_to(jnp.eye(shape[-1], dtype=dtype), shape)


@jax.jit
def fermi_dirac_distribution(energies, beta, mu=0):
    return 1/(jnp.exp(beta*(energies-mu)) + 1)

def make_thermal_orbitals(mf_orbs, mf_energies, beta, rotate_aux=False, tf_orbs=None):
    r"""Build thermal pair orbitals from orthonormal mean-field orbitals.

    ``mf_orbs`` has shape ``(..., n_orbitals, n_sites)`` and
    ``mf_energies`` contains one energy per orbital.
    """
    assert mf_orbs.ndim >= 2
    assert mf_energies.ndim == 1
    assert mf_energies.shape[0] == mf_orbs.shape[-2], f"number of energies and orbitals must be the same but got {mf_energies.shape} and {mf_orbs.shape}"
    ebeta = -beta*mf_energies/2
    wbeta = jnp.exp(ebeta)
    if jnp.iscomplexobj(mf_orbs):
        warnings.warn("We didn't consider this case properly yet.")
    if tf_orbs is not None:
        assert tf_orbs.shape == mf_orbs.shape
    elif rotate_aux:
        tf_orbs = jnp.eye(mf_orbs.shape[0])
    else:
        tf_orbs = mf_orbs
    pair_orbs = jnp.einsum('...ai,...aj,a->...ij', mf_orbs, tf_orbs.conj(), wbeta)    
    return pair_orbs
    





# def _make_spin_mask(hilbert):
#     # return matrix of size (n_fermions, n_fermions) with 0s when they are opposite spins
#     # s = np.array()
#     n_per_spin = hilbert.n_fermions_per_spin
#     n_up, n_dn = n_per_spin
#     if any((n is None) for n in n_per_spin):
#         return None
#     spins = np.array([0]*n_up + [1]*n_dn)
#     spin_mask = (spins[:,None] == spins[None,:])
#     return spin_mask
