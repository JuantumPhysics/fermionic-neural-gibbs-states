import flax.linen as nn
from netket.utils.types import NNInitFunc
from typing import Any, Callable, Sequence, List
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
from src.models.utils import logdetexp_cmplx
# from src.models.utils import logdetexp_cmplx_rowcol as logdetexp_cmplx # more stable version?

from .main import DeepFFNN
from src.utils import safe_log, reim_to_complex_array, dtype_double
from src.models.custom_vit import CustomViT
from src.models.custom_self_att import CustomSelfAttention
from einops import rearrange
from src.models.custom_conv import CircularConv as Conv
from src.models.custom_vit import FMHA, get_translations_from_0

def softabs(x, eps=1e-12):
    return jnp.sqrt(x*x + eps)

def log_cmplx(A):
    if not jnp.iscomplexobj(A):
        A += 0j
    return jnp.log(A)

def log_sinhp1(x):
    return jnp.log1p(jnp.sinh(x))

def pos_floor_param(module, name, init=1.0, floor=1e-4, param_dtype=jnp.float64):
    eps = jnp.array(1e-12, dtype=param_dtype)
    a = jnp.array([init - floor, eps], dtype=param_dtype)
    raw0 = jnp.array(jnp.log(jnp.expm1(jnp.max(a))), dtype=param_dtype)
    raw  = module.param(name+"_raw", jax.nn.initializers.constant(raw0), (), param_dtype)
    return jax.nn.softplus(raw).astype(param_dtype) + floor

# class ScaledLogCosh(nn.Module):
#     init_tau: float = 1.0
#     tau_floor: float = 1e-2
#     dtype: jnp.dtype = jnp.float64
#     @nn.compact
#     def __call__(self, x):
#         raw0 = float(np.log(np.expm1(max(self.init_tau - self.tau_floor, 1e-12))))
#         raw  = self.param("tau_raw", nn.initializers.constant(raw0), (), self.dtype)
#         tau  = jax.nn.softplus(raw).astype(self.dtype) + self.tau_floor
#         return nk.nn.log_cosh(x / tau)

    
class PhiPairOrbitalsDet(nn.Module):
    hilbert: AbstractHilbert
    graph: Graph
    n_layers_orbs: int = 1
    hidden_dim: int = 8
    n_det: int = 1
    output_dim_orbs: int = 4
    small_det: bool = False
    param_dtype: DType = jnp.float64
    parallel: bool = True
    output_activation: Callable = nk.nn.log_cosh
    # output_activation: Callable = nk.nn.log_sinh
    # output_activation: Callable = log_sinhp1
    
    @nn.compact
    def __call__(self, xx, rij_sel=None):
        n_fermions = self.hilbert.n_fermions
        n_fermions_per_spin = self.hilbert.n_fermions_per_spin
        batch_size = xx.shape[0]
        assert xx.shape == (batch_size, n_fermions, n_fermions, xx.shape[-1])
        
        output_dim_orbs = self.output_dim_orbs
        sectors = tuple(n_fermions_per_spin[:-1])
        equal_fermions = all((n == n_fermions_per_spin[0]) for n in n_fermions_per_spin)
        n_spin_subsectors = self.hilbert.n_spin_subsectors
        
        if self.small_det and self.parallel and equal_fermions and n_spin_subsectors >= 2:
            xx = jnp.stack(take_block_diag(xx, sectors, axis1=-3, axis2=-2), axis=1)
            assert xx.shape == (batch_size, n_spin_subsectors, n_fermions_per_spin[0], n_fermions_per_spin[0], xx.shape[-1])
            #xx = nn.LayerNorm(param_dtype=self.param_dtype)(xx)
            PhiVM = nn.vmap(
                DeepFFNN,
                variable_axes={'params': 0},
                split_rngs={'params': True},
                in_axes=1,
                out_axes=1,
            )
            log_phi = PhiVM(
                self.n_det,
                output_dim_per_orbital=output_dim_orbs,
                hidden_dim=self.hidden_dim,
                param_dtype=self.param_dtype,
                layernorm=True,
                n_layers=self.n_layers_orbs,
                use_visible_bias=True,
                output_activation=self.output_activation,
                name="phi_ss",
            )(xx)
            assert log_phi.shape[:2] == (batch_size, n_spin_subsectors)
            # to list, and move n_det to axis 1
            log_phi = [jnp.moveaxis(log_phi[:,i,...], -1, 1) for i in range(n_spin_subsectors)]
            phi_pair_mat = log_phi
            # phi_pair_mat = jax.vmap(lambda *arrs: jax.scipy.linalg.block_diag(*arrs))(*phi)
        else:
            xx_spin = [
                _split(a, sectors, axis=2) 
                for a in _split(xx, sectors, axis=1)
            ]
            phi_pair_mat = []
            # should I layernorm this?
            for i in range(len(xx_spin)):
                row = []
                for j in range(len(xx_spin[0])):
                    if self.small_det and i != j:
                        # will be cut out anyway
                        #phi = jnp.zeros(xx_spin[i][j].shape[:-1])
                        continue
                    else:
                        xx_ij = xx_spin[i][j]
                        log_phi = DeepFFNN( # does RBM style output
                            self.n_det,
                            output_dim_per_orbital=output_dim_orbs,
                            hidden_dim=self.hidden_dim,
                            param_dtype=self.param_dtype,
                            layernorm=True,
                            n_layers=self.n_layers_orbs,
                            use_visible_bias=True,
                            # output_activation=log_cmplx,
                            output_activation=self.output_activation,
                            name=f"phi_s{i}_s{j}"
                        )(xx_ij)
                    log_phi = jnp.moveaxis(log_phi, -1, 1) # move ndet
                    row.append(log_phi)
                if self.small_det:
                    phi_pair_mat += row
                else:
                    phi_pair_mat.append(jnp.concatenate(row, axis=-1))
            
        # phi_pair_mat = list if small_det, with block diag components
        
        if self.small_det:
            assert len(phi_pair_mat) == n_spin_subsectors
            for M, nf in zip(phi_pair_mat, n_fermions_per_spin):
                assert M.shape == (batch_size, self.n_det, nf, nf)
        else:
            phi_pair_mat = jnp.concatenate(phi_pair_mat, axis=-2)
            assert phi_pair_mat.shape == (batch_size, self.n_det, n_fermions, n_fermions)
            
        # in PhiPairOrbitalsDet.__call__, before computing dets

        if rij_sel is not None:
            # keep positive
            # NOTE: needed to increase this from 1.0 in 4x4 to 2.0 in 8x8
            alpha = pos_floor_param(self, "alpha_r", init=2.0, floor=1e-8, param_dtype=self.param_dtype)
        #     # alpha = self.param("alpha_r", jax.nn.initializers.ones, (), self.param_dtype)
        #     rij_sel = jnp.broadcast_to(rij_sel[:,None,:,:], (batch_size, self.n_det, n_fermions, n_fermions))
            # rij2 = rij2 - jnp.mean(rij2, axis=(-2, -1), keepdims=True)
            # std  = jnp.sqrt(jnp.mean(rij2**2, axis=(-2, -1), keepdims=True) + 1e-12)
            # rij2 = rij2 / std
            # add the n_det axis
            rij_sel = jnp.broadcast_to(rij_sel[:,None,:,:], (batch_size, self.n_det, n_fermions, n_fermions))
            
            if self.small_det:
                # rij_sel: (B, F, F)
                # split rij_sel per spin block to match phi blocks
                sections = tuple(int(a) for a in n_fermions_per_spin[:-1])
                rij_blocks = take_block_diag(rij_sel, sections)  # list of (B, nf_s, nf_s)
                phi_pair_mat = [
                    log_phi - (rij_b**2) * alpha
                    for log_phi, rij_b in zip(phi_pair_mat, rij_blocks)
                ]
            else:
                # phi_pair_mat: (B, F, F), rij_sel: (B, F, F)
                phi_pair_mat = phi_pair_mat - (rij_sel**2) * alpha
                
        # add a tiny learnable diagonal to each (determinant) block
        # diag_eps = pos_floor_param(self, "det_eps", init=1e-1, floor=1e-6, param_dtype=self.param_dtype)
        # def add_diag_eps(M):
            # return M
            #WRONG: NOT SELECTED!!!
            # F = M.shape[-1]
            # # this should be in log space (!)
            # return jax.numpy.logaddexp(M, safe_log(diag_eps * jnp.eye(F, dtype=M.dtype)))

        # if self.small_det:
        #     phi_pair_mat = [add_diag_eps(M) for M in phi_pair_mat]
        # else:
        #     phi_pair_mat = add_diag_eps(phi_pair_mat)
        
        phi_pair_mat = dtype_double(phi_pair_mat)
        
        if self.small_det:
            # this means that we remove contributions of 
            # \phi(ri, si; ~rj, ~sj) where si != ~sj
            # this is e.g. the case in UHF pair orbitals
            # since we sum over the same orbitals mu
            # which give 0s if they have a different spin than the row or column particles
            def _make_determinant(*Mx_list):
                logs = jnp.stack([logdetexp_cmplx(Mx) for Mx in Mx_list], axis=0)
                return jnp.sum(logs, axis=0) # sum in logspace (prod)
            logpsi = jax.vmap(_make_determinant)(*phi_pair_mat)
        else:
            def _make_determinant(Mx):
                assert Mx.shape == (n_fermions, n_fermions)
                return logdetexp_cmplx(Mx) # taking exponential here!
            logpsi = jax.vmap(jax.vmap(_make_determinant))(phi_pair_mat)
            
        assert logpsi.shape == (batch_size, self.n_det)
        logpsi = nk.jax.logsumexp_cplx(logpsi, axis=-1)
        assert logpsi.shape == (batch_size,)
        
        return logpsi        
    
    
    


class CombineFinalNodeInfo(nn.Module):
    graph: nk.graph.Graph
    hidden_dim: int = 16
    param_dtype: jnp.dtype = jnp.float64
    activation: Callable = jax.nn.gelu

    @nn.compact
    def __call__(self, node_P, node_A, edge_PA):
        # -- 0) shared node projector (same φ for P and A)
        batch_size = node_P.shape[0]
        proj_nodes = nn.Sequential([
            nn.LayerNorm(param_dtype=self.param_dtype),
            nn.Dense(self.hidden_dim, param_dtype=self.param_dtype),
        ], name="projNodes")
        u = proj_nodes(node_P)  # [B,N,D]
        v = proj_nodes(node_A)  # [B,N,D]
        U, V = u[:, :, None, :], v[:, None, :, :]  # [B,N,1,D], [B,1,N,D]

        # NOTE: absv=True makes buckets symmetric: distv[i,j] == distv[j,i]
        pos_int = np.rint(self.graph.positions).astype(np.int64)  # integer lattice
        Nvecs, distv, _, _ = get_distances_integers(pos_int, self.graph.extent, absv=True)
        # distv: [N,N] integer ids in [0..Nvecs-1]
        alpha_emb = nn.Embed(
            Nvecs, self.hidden_dim, param_dtype=self.param_dtype
        )
        alpha = alpha_emb(distv)            # [N,N,3D] host ndarray
        alpha = jnp.broadcast_to(alpha, (batch_size, *alpha.shape))

        # symmetric pair features (keeps P/A swap-invariance)
        # UV = nn.LayerNorm(param_dtype=self.param_dtype)(U*V)
        # UV = NormAndScale(init_value=1e-2, per_channel=True, param_dtype=self.param_dtype)(U * V)
        UV = U * V
        pair = jnp.concatenate([(U + V)/jnp.sqrt(2), UV, softabs(U - V)/jnp.sqrt(2), alpha], axis=-1) 
        #pair /= jnp.sqrt(pair.shape[-1])  # [B,N,N,3D]
        pair = nn.LayerNorm(param_dtype=self.param_dtype)(pair)

        #
        h = nn.Dense(self.hidden_dim, param_dtype=self.param_dtype, name="pair_fc1")(pair)
        h = self.activation(h)
        h = nn.Dense(self.hidden_dim, param_dtype=self.param_dtype, name="pair_fc2")(h)

        proj_edges = nn.Sequential([
            nn.LayerNorm(param_dtype=self.param_dtype),
            nn.Dense(self.hidden_dim, param_dtype=self.param_dtype),
        ], name="projEdges")
        e = proj_edges(edge_PA)               # [B,N,N,D]
        out = jnp.concatenate([e, h], axis=-1) 
        # out /= jnp.sqrt(out.shape[-1])  # [B,N,N,2D]

        return out
        
        
    

    


# --- helper blocks used by the vmapped branches --------------------------------
class _ProjInputBlock(nn.Module):
    hidden_dim: int
    param_dtype: DType = jnp.float64
    @nn.compact
    def __call__(self, x):
        x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
        x = nn.Dense(self.hidden_dim, param_dtype=self.param_dtype)(x)
        return x

class _HeadProjBlock(nn.Module):
    hidden_dim: int
    param_dtype: DType = jnp.float64
    @nn.compact
    def __call__(self, x):  # x: (B, N, H, Deff)
        x = nn.Dense(self.hidden_dim, param_dtype=self.param_dtype)(x)
        x = rearrange(x, "b i h deff -> b i (h deff)")
        x = nn.Dense(self.hidden_dim, kernel_init=small_variance_scaling(scale=1e-2),
                     param_dtype=self.param_dtype)(x)
        return x

class _OutProjBlock(nn.Module):
    hidden_dim: int
    activation: Callable = jax.nn.gelu
    param_dtype: DType = jnp.float64
    @nn.compact
    def __call__(self, x):  # x: (B, N, D)
        x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
        x = nn.Dense(self.hidden_dim*2, param_dtype=self.param_dtype)(x)
        x = self.activation(x)
        x = nn.Dense(self.hidden_dim, kernel_init=small_variance_scaling(scale=1e-2),
                     param_dtype=self.param_dtype)(x)
        return x
    
    
class BiMHA(nn.Module):
    graph: nk.graph.Graph
    hidden_dim: int = 16
    activation: Callable = jax.nn.gelu
    n_heads: int = 2
    param_dtype: DType = jnp.float64
    
    @nn.compact
    def __call__(self, node_p, node_a):
        # ----- vmapped shared input projection over P/A -----
        ProjVM = nn.vmap(
            _ProjInputBlock,
            variable_axes={'params' : None},                 # share params across P/A
            split_rngs={'params': False},
            in_axes=0, out_axes=0,
        )
        stacked_nodes = jnp.stack([node_p, node_a], axis=0)            # (2,B,N,D)
        v = ProjVM(self.hidden_dim, self.param_dtype, name="ProjInput")(stacked_nodes)  # (2,B,N,D)

        # split heads
        v = rearrange(v, 's b i (h deff) -> s b i h deff', h=self.n_heads)  # s=2

        # shared translation-mixing weights
        alpha = self.param("alpha",
                           jax.nn.initializers.xavier_uniform(),
                           (self.n_heads, self.graph.n_nodes,),
                           self.param_dtype)
        alpha = alpha / jnp.sqrt(self.graph.n_nodes)
        TR = get_translations_from_0(self.graph)                        # (N, N_perm)
        alpha = alpha[:, TR]         # (H, N, N)

        # cross-branch attention: each branch attends to the other
        v_partner = v[jnp.array([1, 0]), ...]                           # swap along s
        x = jnp.einsum('hij,sbjhd->sbihd', alpha, v_partner)            # (2,B,I,H,Deff)

        # ----- vmapped head projection over P/A -----
        HeadVM = nn.vmap(
            _HeadProjBlock,
            variable_axes={'params':None}, split_rngs={'params': False},
            in_axes=0, out_axes=0
        )
        delta = HeadVM(self.hidden_dim, self.param_dtype, name="ProjComb")(x)  # (2,B,N,D)

        stacked_nodes = stacked_nodes + delta

        # ----- vmapped output FFN + residual over P/A -----
        OutVM = nn.vmap(
            _OutProjBlock,
            variable_axes={'params':None}, split_rngs={'params': False},
            in_axes=0, out_axes=0,
        )
        stacked_nodes = stacked_nodes + OutVM(self.hidden_dim, self.activation,
                                              self.param_dtype, name="ProjOut")(stacked_nodes)

        node_p, node_a = stacked_nodes[0], stacked_nodes[1]
        return node_p, node_a            
        
def split_to_int(occ, n_split):
    r""" Split vector of booleans and encode the joint space. """
    occ_spin = jnp.split(occ, n_split, axis=-1)
    occ_spin = jnp.stack(occ_spin, axis=-1)
    x, n = binary_to_int(occ_spin)
    return x, n
    
def get_distances_integers(
    pos, extent, absv=True
):
    Np = pos.shape[0]
    distv, distn = minimal_displacements_and_distances_mod(pos, extent)
    if absv:
        distv = np.abs(distv)
    distv = distv.reshape(-1, len(extent))
    l, distv = np.unique(distv, return_inverse=True, axis=0)
    Nvecs = l.shape[0]
    distv = distv.reshape(Np, Np)

    distn = distn.reshape(-1)
    l, distn = np.unique(distn, return_inverse=True)
    Nnorms = l.shape[0]
    distn = distn.reshape(Np, Np)
        
    return Nvecs, distv, Nnorms, distn

import numpy as np

def minimal_displacements_and_distances_mod(pos: np.ndarray,
                                            extent: tuple[int, int]
                                            ) -> tuple[np.ndarray, np.ndarray]:
    """
    pos:   (N,2) integer coordinates in [0..Lx-1] × [0..Ly-1]
    extent:(Lx, Ly)

    returns:
      disp  : (N, N, 2) minimal-image vectors (integers, antisymmetric)
      dists : (N, N)    Euclidean norms (floats)
    """
    pos = pos.astype(np.int64)
    L = np.array(extent, dtype=np.int64)             # (2,)
    diff = pos[:, None, :] - pos[None, :, :]         # (N,N,2), can be negative

    d = diff % L                                     # (N,N,2) in [0, L-1]
    half = L // 2                                    # floor(L/2) per axis
    even = (L % 2) == 0                              # per axis boolean

    # Subtract L if strictly greater than half,
    # and for even L also when exactly at half and the original diff > 0
    gt_half = d > half
    eq_half = d == half
    tie_break = (even & eq_half & (diff > 0))        # choose sign by original diff
    mask = gt_half | tie_break                       # (N,N,2) booleans

    distv = d - mask.astype(d.dtype) * L              # signed minimal vectors
    distn = np.linalg.norm(distv, axis=-1)            # (N,N)

    return distv, distn

def binary_to_int(x: jnp.ndarray, *, bit_order: str = 'big') -> jnp.ndarray:
    """
    Convert a binary‐encoded tensor into integers along the last axis.

    Args:
      x:         integer array of 0/1, shape (..., n_bits)
      bit_order: 'big'  (x[...,0] is MSB) or
                 'little' (x[...,-1] is MSB)

    Returns:
      ints:      integer array of shape (...) where
                 ints[i,...] = sum_k x[i,...,k] * 2**(n_bits-1-k)  if big-endian
                             = sum_k x[i,...,k] * 2**k            if little-endian
    """
    x = x.astype(jnp.int32)
    n = x.shape[-1]
    if bit_order == 'big':
        # weights = [2^(n-1), 2^(n-2), ..., 2^0]
        weights = 2**jnp.arange(n-1, -1, -1, dtype=jnp.int32)
    else:
        # weights = [2^0, 2^1, ..., 2^(n-1)]
        weights = 2**jnp.arange(0, n, dtype=jnp.int32)
        
    # maximum representable integer with n_bits is 2^n_bits - 1
    n_int = 2**n

    # tensordot over the last axis of x and first of weights
    return jnp.tensordot(x, weights, axes=([-1],[0])), n_int

def join_encodings(arrs, concat=True, gated=False, param_dtype=jnp.float64):
    assert len(arrs) > 0
    if len(arrs) == 1:
        return arrs[0]
    hidden_dim = arrs[0].shape[-1]
    if concat:
        x = concat_broadcast_last_axis(arrs)
        x = nn.LayerNorm(param_dtype=param_dtype)(x)
        return nn.Dense(hidden_dim, param_dtype=param_dtype)(x)
    elif gated:
        return GatedFusion(hidden_dim, param_dtype=param_dtype)(*arrs)
    else:
        assert all(a.shape[-1] == hidden_dim for a in arrs)
        arrs = jnp.broadcast_arrays(*arrs)
        x = sum(arrs)
        x /= jnp.sqrt(len(arrs))
        # x = nn.LayerNorm(param_dtype=param_dtype)(x)
        return x
    
def concat_broadcast_last_axis(arrs: List[jnp.ndarray]) -> jnp.ndarray:
    prefixes = [a.shape[:-1] for a in arrs]
    channels = [a.shape[-1] for a in arrs]
    common_prefix = jnp.broadcast_shapes(*prefixes)
    bcast_arrs = []
    for a, pref, D in zip(arrs, prefixes, channels):
        tgt = common_prefix + (D,)
        bcast_arrs.append(jnp.broadcast_to(a.reshape(pref + (D,)), tgt))
    return jnp.concatenate(bcast_arrs, axis=-1)
    
# def concat_broadcast_last_axis(arrs: list[jnp.ndarray]) -> jnp.ndarray:
#     """
#     Given a list of arrays [A1, A2, ..., Ak], where Ai.shape = prefix_i + (Di,),
#     broadcast each Ai up to the common prefix shape, then return
#         concat([Ai_bcast], axis=-1)
#     of shape common_prefix + (sum Di,).

#     Raises if any Ai.ndim < 1 or if prefixes are not broadcastable.
#     """
#     # 1) split into prefixes and channel dims
#     prefixes = [a.shape[:-1] for a in arrs]
#     channels = [a.shape[-1]  for a in arrs]

#     # 2) compute the broadcasted prefix shape
#     common_prefix = jnp.broadcast_shapes(*prefixes)

#     # 3) broadcast each array to common_prefix + (Di,)
#     bcast_arrs = []
#     for a, D in zip(arrs, channels):
#         if a.ndim < 1:
#             raise ValueError("Each array must have at least 1 dimension")
#         # reshape to (prefix_i, Di)
#         a_shaped = a.reshape(prefixes.pop(0) + (D,))
#         # target shape = common_prefix + (Di,)
#         tgt = common_prefix + (D,)
#         bcast_arrs.append(jnp.broadcast_to(a_shaped, tgt))

#     # 4) concatenate on the last axis
#     return jnp.concatenate(bcast_arrs, axis=-1)

class GatedFusion(nn.Module):
    hidden_dim: int = 16
    param_dtype: DType = jnp.float64
    
    @nn.compact
    def __call__(self, *encs) -> jnp.ndarray:
        # all encs[i].shape = (..., H)
        H = self.hidden_dim
        # 1) broadcast & concat
        xs = jnp.concatenate(jnp.broadcast_arrays(*encs), axis=-1)  # (..., k·H)
        # xs /= jnp.sqrt(xs.shape[-1])
        xs = nn.LayerNorm(param_dtype=self.param_dtype)(xs)
        # 2) compute gates
        gates = nn.Dense(len(encs), name="fusion_gate", param_dtype=self.param_dtype)(xs)        # (..., k)
        alpha = nn.softmax(gates, axis=-1)[..., None]                  # (..., k, 1)
        # 3) weighted sum + project back
        stacked = jnp.stack(encs, axis=-2)                         # (..., k, H)
        fused   = (alpha * stacked).sum(axis=-2)                       # (..., H)
        return nn.Dense(H, name="fusion_out", param_dtype=self.param_dtype)(fused)               # (..., H)
    
def copy_subsectors(M, n_sectors, *, axis1, axis2):
    assert axis2 > axis1, f"got {axis1} >= {axis2}"
    Mrow = jnp.concatenate([M]*n_sectors, axis=axis2)
    Mfull = jnp.concatenate([Mrow]*n_sectors, axis=axis1)
    return Mfull

# bipartite_pair_mlp.py
from typing import Optional, Tuple
import jax
import jax.numpy as jnp
from flax import linen as nn


# ---- small-init helpers ------------------------------------------------------

def small_normal(std: float = 1e-2):
    """Normal init with small std; good for final heads / multiplicative paths."""
    return nn.initializers.normal(stddev=std)

def small_variance_scaling(scale: float = 0.1, mode: str = "fan_in"):
    """~0.1x LeCun by default; good for hidden layers on the multiplicative branch."""
    return nn.initializers.variance_scaling(scale=scale, mode=mode, distribution="truncated_normal")

class LayerScale(nn.Module):
    init_value: float = 1e-3
    param_dtype: DType = jnp.float64
    per_channel: bool = False
    
    @nn.compact
    def __call__(self, x):
        if self.per_channel:
            dim = x.shape[-1]
        else:
            dim = 1        
        gamma = self.param("gamma", nn.initializers.constant(self.init_value), (dim,), self.param_dtype)
        return x * gamma

class NormAndScale(nn.Module):
    init_value: float = 1e-1
    param_dtype: DType = jnp.float64
    per_channel: bool = False
    
    @nn.compact
    def __call__(self, x):
        x = nn.LayerNorm(param_dtype=self.param_dtype)(x)
        x = LayerScale(init_value=self.init_value, param_dtype=self.param_dtype, per_channel=self.per_channel)(x)
        return x
    
# class PosFloor(nn.Module):
#     floor: float = 1e-3
#     init: float = 1e-2
#     param_dtype: jnp.dtype = jnp.float64
    
#     @nn.compact
#     def __call__(self):
#         """ Make sure it never goes to 0. """
#         raw = self.param("raw", nn.initializers.constant(np.log(np.expm1(self.init))), (), self.param_dtype)
#         return jax.nn.softplus(raw) + jnp.asarray(self.floor, dtype=self.param_dtype)

# class ResidualGate(nn.Module):
#     """x + gate() * f(x); gate has a positive floor so it never dies."""
#     init: float = 1e-3
#     floor: float = 1e-4
#     per_channel: bool = False
#     param_dtype: jnp.dtype = jnp.float64
    
#     @nn.compact
#     def __call__(self, x, delta):
#         if self.per_channel:
#             dim = x.shape[-1]
#             raw = self.param("raw", nn.initializers.constant(np.log(np.expm1(self.init))), (dim,), self.param_dtype)
#             gate = jax.nn.softplus(raw) + self.floor
#         else:
#             raw = self.param("raw", nn.initializers.constant(np.log(np.expm1(self.init))), (), self.param_dtype)
#             gate = jax.nn.softplus(raw) + self.floor
#         return x + delta * gate

@partial(jax.jit, static_argnames=("sections", "axis1", "axis2"))
def take_block_diag(M, sections, axis1=-2, axis2=-1):
    blocks = []
    row_split = _split(M, sections, axis=axis1)
    for i in range(len(row_split)):
        col_split = _split(row_split[i], sections, axis=axis2)
        blocks.append(col_split[i])
    return blocks


def _split(M, sections, axis=0):
    sections = tuple([int(s) for s in sections])
    return __split(M, sections, axis=axis)


@partial(jax.jit, static_argnames=("sections", "axis"))
def __split(M, sections, axis=0):
    """Split an array along an axis at the supplied boundaries."""
    # return jnp.split(M, sections, axis=axis)
    out = []
    assert isinstance(sections, tuple), "got type = {}".format(type(sections))
    start = 0
    # don't forget the last part (!!!)
    for i, end in enumerate(sections + (M.shape[axis],)):
        if axis == 0:
            Msel = M[start:end,...]
        elif axis == 1:
            Msel = M[:,start:end,...]
        elif axis == 2:
            Msel = M[:,:,start:end,...]
        elif axis == -1:
            Msel = M[...,start:end]
        elif axis == -2:
            Msel = M[...,start:end,:]
        elif axis == -3:
            Msel = M[...,start:end,:,:]
        else:
            raise NotImplementedError(f"todo: axis={axis}")
        out.append(Msel)
        #
        start = end
    return out

